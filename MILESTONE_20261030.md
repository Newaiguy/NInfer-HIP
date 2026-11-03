# NInfer-on-HIP (gfx1201) 里程碑记录 — 2026-10-30

目标（用户设定）：RX 9070 XT 16GB 上跑 Qwen3.8-27B GSQ IQ3_S，**128K 上下文可用**、速度尽量逼近硬件极限、能力不低于原 IQ3_S。
本次构建：`D:/ninfer-hip-migrate/build/ninfer_mini_nordc.exe`（int4 = `--kv rk4v4-e8`）

---

## 1. 今天解决的根本问题：长上下文"读不到上下文"

症状：短提示正常，~3K token 以上开始抄错字符（`7F3K9Q` → `7K9XQ`）、16K 以上答非所问、32K int4 输出乱码。
决定性证据链：
1. 同一份 **token id 序列**（llama-tokenize 产出）喂两边：llama.cpp 答对，我们答错 ⇒ 与分词/模板无关。
2. KV dump（`NINFER_KV_DUMP_SEQ`）两次运行逐字节相同（kpages/vpages/kscale/vscale/tables 全部 sha 一致）⇒ 写入侧没问题。
3. `NINFER_ATTN_SIMT=0` 切到 WMMA 内核就答对、默认 SIMT 就错，速度几乎不变 ⇒ 锁定 `decode_t1_simt.cuh`。

**根因 A：`partial_m` 双重 scale。** `partial_m[stat] = m[r] * scale`，而内核内部的 `m[]` 已经在 scaled 域（`bmax = fmaxf(bmax, s*scale)`），reduce 端 `small_t.cuh:187` 又按 scaled max 合并 split ⇒ 跨 split 权重 `exp(m_s - max_s)` 被压平成近似均匀，**每个 decode step 的 attention 都变成了错的 split 加权平均**。量级仍合理，所以文本通顺、只在检索稀有 token 时露馅。splits=1 时权重恒为 1，故"有时对有时错"。

**根因 B：在线 softmax 归一化域错乱。** 每个 8-key batch 的指数归一到批内最大 `m_upd`，而累加器 `o/l` 活在运行最大 `m` 域，`alpha` 只缩放旧累加器 ⇒ 只要运行最大不是本批产生的，新 key 权重被放大 `exp(m - m_upd)` 倍。参考实现 `small_t_bf16.cuh:337-348` 用的是合并后最大 `nm0/nm1`。修法是引入 `beta = exp(m_upd - m_new)`，`l = l*alpha + l_batch*beta`，`p = exp(s*scale - m_new)`。

修复后正确性矩阵（needle 唯一答案，全部实测通过）：1K / 4K / 8K / 16K / 23K / 32K(bf16+int4) / 48K(int4) / 96K(int4) 全对。

---

## 2. 性能矩阵（同机实测，串行无并发干扰）

| 上下文 | KV | prefill t/s | decode t/s | 备注 |
|---|---|---|---|---|
| 4K (2898) | bf16 | 826 | 36.7 | |
| 12K (17507) | bf16 | 732 | 30.7 | MTP dw2 **47.0 (+46%)** |
| 32K (31483) | bf16 | 807 | 31.2 | MTP dw2 **44.8 (+44%)** |
| 32K (24231) | int4 | 737 (chunk 4096) / 670 (chunk 1024) | 30.0–30.5 | |
| 48K (48378) | int4 | 500 | 24.6 | |
| 96K (96933) | int4 | 345 | 19.4 | MTP 负收益 |
| 128K (127594) | int4 | 218 | 18.9 | |

**硬件上限**：11.75GB 权重 / 640 GB/s ≈ 18.4ms/step ⇒ **纯自回归天花板 54 t/s**；要超过它只能靠推测解码（权重读一次出多 token）。当前 12K/32K 的 44–47 t/s 已经是带宽上限的 82–87%。

---

## 3. 今天被实测否定的杠杆（不要再重复）

- decode 分段数 32 / 64 / 85 splits：31.18 / 31.05 / 31.00 ⇒ 零收益。
- int4 读路径向量化（8 次单字节 load → 1 个 32-bit word + 1 个 group scale）+ 写回自然序：+1%。
- 把 V 行预取到 softmax 屏障之前（原来 int4 是唯一没做的格式）：+1.8%。
- `__launch_bounds__` 强制 2 CTA/CU（提占用率）：无收益。
- 把 rk4v4-e8 路由到 WMMA 张量核内核：输出垃圾（该实例从未被跑过），且更慢。
- prefill chunk 4096 在 96K 上下文挂死（10 分钟无输出，杀进程）；32K 用 4096 有效（+10.6%）。

---

## 4. 剩余卡点（已量化）

1. **decode attention 效率**：48K 下 13.4ms/step（消融实测：base 41.3ms，跳过 attention 27.9ms），int4 KV 只有 867MB ⇒ **65 GB/s，是带宽下限 1.4ms 的 9 倍距离**。结构性原因：`decode_t1_simt.cuh:440` 每个 8-key batch 有 **3 个 `__syncthreads()`**，每个 CTA 要串行跑 ~190 轮。改法：warp 独占 key 区间（去掉块内屏障）或 batch 8→32。
2. **prefill attention 效率**：实测只有 **0.6–0.8 TFLOPS**（bf16 张量核峰值的 1/80）。拟合 T(n)=1.03ms·n + 1.93e-8·n² ⇒ 128K 时 attention 占 prefill 的 70%（约 314s / 585s）。并行度太低：chunk 1024 时只有 16 q-tile × 4 kv-head = 64 个 CTA，而 GPU 有 32 CU。改法：chunk 加大（已验证 +10.6%）或 flash-decoding 式 split-K。
3. **MTP ≥64K 负收益**：`decode_t1_wmma_launch.cu:886` 的 verify 对每个 draft token 各跑一遍全窗口 attention（KV 重读 3 次）。改法：verify 批量化（KV tile 读一次算多行 q），或按上下文长度自动关 MTP。
4. dflash2 坏路径（decode 5.6、输出垃圾）；int8 KV（Int8Group64）非确定性；fp8 的 QK 是 `ops/common/mma.cuh:584-590` 的 `__builtin_trap()` 桩。

---

## 5. 本次用到的工具铁律（踩过的坑）

- 链接必须 `$env:NINFER_NORDC='1'; python probe_rebuilt/link_exe.py`，否则产物是 `build/infer_mini.exe`，看起来"构建没生效"。
- 有测试进程在跑时链接会 `permission denied`（lib 已 swap，只差重链）⇒ 构建脚本必须先 taskkill 再等 2 秒。
- 读日志一律 python 以 utf-8 打开；PowerShell `>`/`*>` 会写成 UTF-16LE 并制造 GBK 二次编码假象（曾把通顺中文误判成乱码）。
- 判断"引擎读不读得到上下文"的唯一可靠判据：① llama.cpp 同 id 对拍；② 强制前缀单 token（`The secret word is` → 首 token 是否 ` kumquat`）。`NINFER_ATTN_XCHECK` 仪器**不能**当 oracle（正确的 case 也报 24/24 head 全错）。
- 语料：`D:/ninfer-hip-migrate/tasks_*.txt` 放在仓库根目录（不是 build/）；首行必须 `###ID <name>`；正文任何以 `#` 开头的行都会被当成新任务分隔符。
