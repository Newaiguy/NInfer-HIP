# 🚀 交接文档 B28：MTP/DFlash2 实测结论 + 未竟工作（2026-10-10 深夜）

> **本会话结论**：MTP 链路已完全跑通（绕过 AMD multiblock 崩溃），**实测接受率 ~15%，net 22-24 t/s < 基线 28.4，无正收益**；DFlash2 模型齐全但 **q4 缺 4 个 shape kernel，未跑通**。用户指令"今天到此为止，做个记录"。上一份：`HANDOFF_B27_MTP_DFLASH2.md`。

## 一、MTP 实测结论（已实锤，链路正确，收益为负）

### 为什么之前 "MTP round 坏" —— 根因是 AMD 特有问题，已绕过
1. **采样分支 multiblock 崩溃**：投机 accept 走 `speculative_accept_greedy_drafts_kernel`（采样分支 temp>0/penalty≠0）。对 token_domain=248077，launcher 选 multiblock（partial+group finalize），但 group finalize 在 gfx1201 上 **atomicAdd(group_done) 不生效、finalize=0、count=0**，抛 "MTP batch returned invalid row metadata"。
   - 调试过程：launcher 回读 group_done0=0、finalize=0，partial_keys 有值、gk（group 区）有值 → finalize 第一阶段执行但 atomicAdd 段不执行 → 深挖 WarpMergeSort/共享内存 无果。
   - **绕过方案（已生效）**：该内核 275 行 `if (sampler_multiblock_ok(...)) return;` 掐死了 single-block 大词表路径。用 `NINFER_ACCEPT_FORCE_SINGLE` 宏放行 single-block（其 `sampling_build_truncated_block_fast` 每线程扫局部 top-20，专为大词表设计），launcher 用 `NINFER_ACCEPT_SINGLE=1` 强制 single-block → **count=1 正常、round 连续推进**。
   - compile_one.py **已默认加 `-DNINFER_ACCEPT_FORCE_SINGLE`**（MTP 修复核心，勿删）。launcher 的 `NINFER_ACCEPT_SINGLE` 是运行时 env，跑 MTP 必须设（或后续把 launcher 默认改 single）。

2. **MTP 接受率 ~15%（链路正确，头能力/状态流问题）**：
   - k=1 实测：绝大多数 round `count=1 accepted=0`，偶发 `count=2 accepted=1`，接受率约 1/6。decode 22-24 t/s < 基线 28.4。
   - **决定性证据**：`--lm-head-draft`（用 target 自己的 lm head 当草稿）+ temp 0 + penalty 0，**依然 0 接受率**——draft 与 verify 用同一模型同一位置却系统性不一致 → **draft 生成的 hidden 状态流与 verify 不一致**（proposal 头投影的 hidden ≠ target 验证路径的 hidden），不是简单"模型头预测差"。
   - `NINFER_MTP_TEACHER=1`（喂 target 真实 token 进 AR 链）接受率改善到 count=2 accepted=1 → **AR 步本身正确，是 draft 输入漂移**。
   - verify 侧 dump 核对过：cache_positions/rope_positions 正确（base, base+1...），verify_ids 正确，target_tokens 是真实 argmax → **verify 判定正确**。

3. **模型组件（已解析模型头部确认）**：`mtp`（Qwen3_5MTP）+ `dflash2`（DFlash2DraftModel 5层）+ `proposal`（indexed 131072 行）**全都在**。MTP 不需要挂外部草稿。

## 二、DFlash2 状态（模型齐全，缺 kernel，未跑通）

- `--spec dflash2` 报 `q4 linear: unsupported shape` → 已加诊断 `[q4-shape]` 打印实际 n/k：**n=5120 k=25600**（feature_projection，5×5120）。
- DFlash2 草稿模型全部 q4 权重形状（枚举自 config）：
  - attention query (4096,5120)、key/value (1024,5120)、output (5120,4096)
  - mlp gate_up (34816,5120)【已有】、mlp down (5120,17408)
  - feature_projection (5120,25600)、hidden_projection (256,5120)
  - proposal head (131072,5120)【已有】
- **缺 4 个 shape**：5120×4096、5120×17408、5120×25600、256×5120。
- **已做**：q4_shapes.h 加 4 个声明、q4_dispatch.cpp 注册 4 个入口、新建 shapes/n5120_k4096.cu、n5120_k17408.cu、n5120_k25600.cu、n256_k5120.cu（复制 n5120_k6144/n131072_k5120 改 K）。
- **编译状态**：n5120_k4096 ✅、n256_k5120 ✅（.o 已生成**未 swap**）；n5120_k17408 ❌、n5120_k25600 ❌（static_assert：gemv schedule `kGroupsPerWarpTile≤32`，17408/64=272、25600/64=400 超限；`Q4GemvR1Q8DirectSchedule` 用 GroupsPerWarp=80 超 32 也不适用）。
  - 修复方向：大 K 的 GEMV 需改 schedule（多 warp 分摊 row 或改 `WarpsPerRow`/分组策略），或直接只保留 ksplit/mma 路径（t>1 时），decode t=1 的 GEMV 需新 schedule。
- **注意**：新 shape 的 .o 未 swap 进 lib，当前 exe 的 q4 表仍旧（继续会报 unsupported）。

## 三、今日源码改动清单（相对 B27 基线）

| 文件 | 改动 | 状态 |
|---|---|---|
| `probe_rebuilt/compile_one.py` | 默认加 `-DNINFER_ACCEPT_FORCE_SINGLE` | ✅ 保留（MTP 修复核心）|
| `ops/kernel/speculative_round.cuh` | 275 行 multiblock return 加 `#if !defined(NINFER_ACCEPT_FORCE_SINGLE)` 放行；诊断 printf 已全部清理 | ✅ 保留放行、清诊断 |
| `ops/kernel/sampling_device.cuh` | 曾加 AMD-safe fallback（candidates 清零+标量合并），后恢复备份（未采用，因 root cause 是 275 行 return） | ✅ 已还原 |
| `ops/launcher/speculative_round.cu` | 加了 NINFER_ACCEPT_SINGLE 强制 single + NINFER_ACCEPT_DBG 诊断（运行时 env 门控） | ⚠️ 诊断代码仍在，建议后续清理（保留 FORCE_SINGLE 时 launcher 可默认 single）|
| `models/qwen3_5/program/speculative/mtp.cpp` | NINFER_MTP_DEBUG 下加 cache_positions/rope_positions dump | ✅ 保留（诊断有用）|
| `ops/linear/q4/q4_shapes.h` + `q4_dispatch.cpp` | 加 4 个新 shape 声明/注册 + `[q4-shape]` 诊断 | ⚠️ 表已注册但 kernel 未全编译，当前 exe 未含 |
| `ops/linear/q4/shapes/n5120_k4096.cu` `n256_k5120.cu` | 新建（可编译） | ⚠️ 已编译未 swap |
| `ops/linear/q4/shapes/n5120_k17408.cu` `n5120_k25600.cu` | 新建（编译失败，gemv schedule 约束） | ❌ 需改 schedule |

**备份**：`backup_b265/speculative_round.cu.bak`、`sampling_device.cuh.bak`（其余改动前源文件均在 ninfer/src 可 diff）。

## 四、下一步任务书（下次会话）

1. **跑通 DFlash2**（投机里最有希望正收益的，5 层小模型直接预测，无 AR 误差累积）：
   - 先解决大 K GEMV：n5120_k17408/n5120_k25600 的 schedule（改 WarpsPerRow 或分组），或确认 decode t=1 时走 ksplit 可行
   - swap 4 个 shape .o → link → 冒烟 `--spec dflash2 --draft-tokens 4`
   - 后续可能还有更多 q4 shape 缺失（DFlash2 路径深度未知），逐个补
2. **MTP 若要救**（可选）：查 draft 状态流——draft0 的 hidden 来源（proposal_argmax 用的 final_hidden）与 verify 的 hidden 路径为何不一致。但**当前结论是无正收益**，除非解决状态流不一致，否则不必继续。
3. 投机路径 cap 验证（ctx 512，cap75/55 逐字）——MTP 跑通时顺带验。
4. **发布 GitHub 前**：清理 launcher 的 NINFER_ACCEPT_DBG 诊断；决定 NINFER_ACCEPT_FORCE_SINGLE 是否作为正式 AMD 修复保留（建议保留并让 launcher 默认 single-block）；q4 新 shape 文件 + sources.cmake 补全（**sources.cmake 还没加新 shape！** 交接时用 compile_one 编译的，若走 CMake 全量构建需补）。

## 五、基线（不变）
- int8 @32k graph 27.7-28.4 t/s（cap75/55 逐字正确）；no-graph 23.3
- exe：`build/ninfer_mini_nordc.exe`；回滚：`backup_b265/infer_mini_nordc_night.exe`
- 模型：`E:\ninfer-models\Ternary-Bonsai-2-27B-ninfer-v3.ninfer`

> 纪律：改前备份；只看墙钟 + QPC 计时；cap 用 ctx 512；发布等用户确认。
