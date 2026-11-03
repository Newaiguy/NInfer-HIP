# HANDOFF — 2026-10-15（夜间暂停存档，明天续）

## 一句话状态
乱码第一个根因**已实锤并修复**（artifact v/z 权重 stride-3 交织 → 已解交织，61 段与 GGUF 逐字节一致）；
第二个 bug **定位中**：conv 环节 ✅（cos=1.0）、state 初始化 ✅（0% 非零），但 scan 输出（engine `gdn_o`）与 CPU 参考不匹配，尚未定位。
**卡点：数据跨 run 混用** —— 已准备好"同 run 全套 dump"的执行条件，明天跑。

---

## ✅ 已确认事实（铁证）

### 根因 1：artifact v/z 段 stride-3 交织存储（已修复）
- GGUF `blk.L.attn_qkv.weight` 的 **v 段**（6144 行）与 `blk.L.attn_gate.weight`（z，6144 行）
  在 ninfer artifact（weight/000000 等对象）里被 **stride-3 交织**：48 个 128 行块按 `{b, b+16, b+32}` 重排。
- **公式**：`artifact block b → GGUF block 16*(b%3) + b//3`；反解 `b = 3*(gb%16) + gb//16`。
- q/k 段（2048+2048）**不交织**，与 GGUF 一致 —— 这就是 attention 验证通过、GDN 乱码的原因。
- 官方（lucebox `gguf_target_loader.cpp:638`）直读 GGUF 顺序，view 成 head-major `[head_v_dim=128, num_v_heads=48]`。
- ninfer 引擎 view 也是 head-major `[128, 48]`，读 artifact 交织段 → 错位。

### 修复（已应用，已验证）
- 脚本 `D:\ninfer-hip-migrate\build\apply_patch_deinterleave.py`（**注意：这是修正版，按每段自己的 block_bytes**）
- 应用到 `E:\ninfer-models\qwen3_8_27b_gsq_iq3s.ninfer`，61 个 v/z 段全部解交织。
- 验证：`verify_full_deinterleave.py`（61 段 == GGUF head-major，**ALL OK: True**）。
  ⚠️ 早期版本用 `targets[0]` 的 block_bytes 套所有层（IQ4_XS=136 vs IQ3_S=110 混用）→ 写坏了 block 28-47，
  已从 `.bak` 恢复重打。
- 备份：`E:\ninfer-models\qwen3_8_27b_gsq_iq3s.ninfer.bak`（11.7GB，勿删）。

### 修复后数值验证
- `verify_gdn_z.py` / 内联脚本：engine qkv 全段 cos≈0.993、**z cos≈0.992**（与 GGUF @ h）✅
- `verify_layer0_gdn_cpu.py` 曾跑出 conv 后 q/k/v 与 CPU 完全一致（cos=1.0）✅

---

## 🔍 当前卡点：scan 输出不匹配（第二个 bug）

### 过程
1. CPU 参考：q/k/v（post-conv，已=GGUF）= reshape(16,128)/(16,128)/(48,128) head-major；
   `state = beta*v⊗kn; o = beta*v*(kn·qn)*scale`，T=1、state0=0。
2. engine `gdn_o`（6144×1 bf16）与 CPU 结果 `cos=-0.14`，vh0 的逐 dim 比例不一致（2.11/0.16/0.33...）。
3. 排除：normalize 组合（norm/norm、raw/raw、mixed）都试过 ✓；bf16 精度无关 ✓；
   `recurrent_state_in` probe 显示 **state0 全零**（786432 元素 0%）✅；
   conv_w 布局（artifact bf16 [4,10240]）→ conv q/k/v cos=1.0 ✅。
4. **最大嫌疑：数据跨 run 混用** —— `gdn_q/k/v/o.bin` 是 20:27 旧 exe dump，`gdn_qkv/z.bin` 是 22:57 新 exe dump。
   **必须同一 run 的全套 dump 才能对拍。**

---

## 🌙 今晚已完成（2026-10-15 深夜）

1. **崩溃段隔离**：`text.cpp:1336-1361` 的 `conv_state_in` dump 段（在 conv 前 dump state，
   疑似触发 `causal_conv1d.cu:163 hipErrorLaunchFailure`）从 `NINFER_CONV_PROBE` 独立为
   **`NINFER_CONV_STATE_DUMP`**（默认不开）。备份：`text.cpp.bak_convstatedump`。
2. **exe 已重编译重链**：`build/ninfer_mini_nordc.exe`（23:29）已包含此改动 + 原有全部探针。
3. **bat 已更新**：`build/_run_clean_full.bat` 现在开
   `NINFER_GDN_STATE_PROBE + NINFER_GDN_PROJ_PROBE + NINFER_GGUF_MIX_PROBE + NINFER_CONV_PROBE`，
   **不开** `NINFER_CONV_STATE_DUMP`（避开崩溃段）。
   → 一次运行应产出全套同 run dump：gdn_q/k/v/o/on/z/qkv/h/g/beta/state_in。

---

## 📋 明天下一步（优先级排序）
1. **跑 `cmd //c _run_clean_full.bat`**，然后确认 `build/gdn_*.bin` 时间戳全部一致（同一 run）。
2. **同 run 对拍 scan**：用同 run 的 q/k/v/beta/g → CPU scan → 对比 o。若仍不匹配，逐个看：
   - `make_coordinates` 的 `dv_base`（state_tile*16+warp*4）与 `dqk_base`（lane*4）对 state 索引是否正确；
   - `readout_and_store` 输出位置 `output[dv_base+lane]`（head-major 128）。
3. **若 scan 过**：继续 out_proj（`gdn_on` → ssm_out @ on + residual）→ FFN → attention → 逐层 push 到 logits。
4. **疑似点**：engine `gdn_o` 的 view 是 `{head_dim, heads}` dim-major 还是 head-major —— **用同 run 数据实测判定**，
   不要从代码猜。kernel 写 `out + (token*H_v + vh)*128`（head-major），dump 应 reshape(48,128)。
5. 修完文本乱码 → 重测 32k/100k 速度 → GitHub 发布等用户确认。

## 环境/杂项
- 摸鱼排查时发现 `luce_server.exe` 后台挂很久（2.3GB）→ 已 taskkill（PID 10480）。
- `.ninfer` 已修复（解交织后），`.bak` 备份在（11.7GB 勿删）。
- `S:\NLP自然语言\Qwen3.8-27B-GSQ-RCO-IQ3_S.gguf` 是 GGUF 源（偏移见各脚本，DATA_BASE=10994848）。
- **用户明确说今晚不测了，明天（10-16）继续。**