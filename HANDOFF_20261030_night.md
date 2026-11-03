# NInfer-on-HIP 状态交接（2026-10-30 晚）

## 结论一句话
长上下文正确性彻底修好（4K→126K 全部命中 needle），短上下文 55 t/s 已到显存带宽物理上限，
128K 上下文 23.5 t/s（上限 45.6 t/s，还差 2×）。128K 上 100 t/s 在这张卡上物理不可能。

## 1. 正确性：两个根因（已修，文件 `ninfer/src/ops/softmax_attention/dense/causal_cache/decode_t1_simt.cuh`）
1. `partial_m[stat] = m[r] * scale;` → 改成 `partial_m[stat] = m[r];`
   内核的 `m[]` 已在 scaled 域，reduce 端（`small_t.cuh:187` `weight = expf(m - maximum)`）要求的也是
   scaled max。双重 scale 把跨 split 权重压平成近均匀 → 每步 attention 是错的加权平均。
2. 在线 softmax 归一化域错乱：批内指数归一到 `m_upd`、累加器在运行最大 `m` 域，缺 `beta`：
   `beta = (m_upd == -inf) ? 0 : exp(m_upd - m_new)`；`l = l*alpha + l_batch*beta`；`p = exp(s*scale - m_new)`。
   参考实现是 `small_t_bf16.cuh:337-348`（用合并后 `nm0/nm1`，不是 `bm0`）。
连带修好了 32K int4 偶发 `hipErrorLaunchFailure`。

验证（答案唯一 `7F3K9Q` / `K8M2Q9`）：1K/4K/8K/16K/23K/32K(bf16+int4)/48K/96K/126K 全 ✓。

## 2. 速度现状（graph on，串行，无并发）
| 上下文 | AR decode | MTP dw2 | prefill |
|---|---|---|---|
| 529 | 37.7 | **55.4**（+47%） | 424 |
| 5850 | 36.3 | 75.0（+107%，仅 2 轮，噪声大） | 890 |
| 12K bf16 | 32.2 | 47.0 | 730 |
| 32K bf16 | 31.6 | **44.8**（+42%） | 756 |
| 32K int4 | 33.5 | — | 662 |
| 48K int4 | 30.4 | **34.9**（+15%） | 497 |
| 96K int4 | 25.7 | 25.7（打平） | 346 |
| 126K int4 | 23.5 | — | 291 |

短上下文 55.4 t/s = 权重 ~11GB ÷ 640 GB/s ≈ 54 t/s 的物理上限，已跑满。

## 3. 本阶段做的提速改动
- **warp 局部在线 softmax**（`decode_t1_simt.cuh`）：每个 warp 独占一段 key 区间，循环内零屏障，
  结束一次 flash 合并。原来每 8 个 key 一次整块 softmax（3 个 `__syncthreads()`/批）。
- **int4 默认 2-row CTA**（`decode_t1_wmma_launch.cu` 的 `simt_group` lambda：`return !KInt4E8`）：
  48K +8.3%、96K +8.8%；bf16 反向（行宽 1024B 冗余读不进 L2，自动保持全组）。
- 收益累计：48K 24.6→30.4，96K 19.36→25.7，32K int4 30.0→33.5。

## 4. 已否证的杠杆（不要再撞）
decode：分片数（4/8/11 CTAs per SM 全无差）、`__launch_bounds__` minBlocks 1/2/4、4-key 展开 +
forced-live、int4 读路径改连续 8 dim/lane（含 shared memory 旋转版）、V 行预取、witness ALU 移出热路径。
GEMV：multi-column(T=3) 的 `vec_rows` 4→2 + `vec_step` 4→2 + unroll 4（`ggml_bridge_vec.cuh`，
已改、已验正确、**零收益**，备份 `.bak_mtcols_20261030`）。

## 5. 下一步（按价值排序）
1. **MTP verify 批量化**：现在 verify 是"每个 draft token 独立跑一遍全窗口 attention"
   （`decode_t1_wmma_launch.cu:886` `for (t < tokens) launch_partials_for_storage(...)`），
   所以 96K 以上 MTP 只打平。改成 3 个 token 共享一次 KV tile 读 → 96K/126K MTP 应有 1.5×。
2. **长上下文 attention 带宽**：48K 8.5ms/867MB = 102 GB/s，96K 18ms，126K 23ms（占 42.6ms 的 54%）。
   已排除 occupancy/spill/展开/向量化，怀疑是每 warp 每 key 只有 4B 的 load 粒度 + 大量冗余读。
   候选：每 lane 一次 16B（8 lane 共担一个 key，warp 覆盖 4 个 key，reduce 改 3 轮 shfl）。
3. MTP 每轮代价随 T 非线性上升（实测每轮：T=1 26.5ms / T=2 29.5ms / T=3 44.7ms / T=4 69ms），
   说明 verify 内部有超线性的东西（尚未定位；`--no-graph` + `NINFER_PROFILE_*=1` + MTP 会挂死，注意）。
4. prefill 长上下文（32K 756 / 48K 497 / 96K 346 / 126K 291 t/s）是 window 线性项的自然结果，
   若要提速只能重写 prompt attention 内核；`NINFER_PREFILL_CHUNK=2048` 在 96K 未测（4096 会挂）。

## 6. 环境铁律（新增）
- `probe_rebuilt/link_exe.py` 必须带 `$env:NINFER_NORDC='1'`，否则产物是 `build\infer_mini.exe`
  而 `build\ninfer_mini_nordc.exe` 时间戳不变（会误判构建没生效）。
- 测试运行期间 link 会 permission denied（先 `taskkill /F /IM ninfer_mini_nordc.exe`，且别在测试跑时 taskkill）。
- GEMV 存根 TU（`ops/linear/gguf/ggml_vec_iq3_s.cu`）重编必须带
  `NINFER_EXTRA_DEFS='-DNINFER_VEC_DEBUG_OFF'`，约 110s；`small_t.cu` 是巨型 TU（15-20 分钟）。
  `probe_rebuilt/swap_lib.py` 换的是 `build_nordc/ninfer_hip.lib`（GEMV obj 也在里面，已确认）。
- `compile_one.py` 永远 exit 0，真实判据 = 输出里的 `rc=N <obj>` 行。
- 读日志一律 python utf-8（`build/_sh*.py`）；PowerShell `>/`*>` 会写 UTF-16LE 且 GBK 二次编码。
- `===IDS` 打印的是 token id：22='7' 37='F' 18='3' 42='K' 24='9' 48='Q' 17='2' 23='8' 44='M'。
- 语料在 `D:/ninfer-hip-migrate/tasks_*.txt`（根目录，不在 build/）。真 128K 语料 = `tasks_true128k.txt`
  （6349 行 / 126303 token / needle `Remember this code: K8M2Q9.` 在中段）。

## 7. 产物
- 引擎：`D:\ninfer-hip-migrate\build\ninfer_mini_nordc.exe`（当前最新，含全部修复）
- 早前备份：`build\engineFIX2.exe`、`build\infer_mini_nordc.exe.bak_int4s8`
- 被改源码的备份：`decode_t1_simt.cuh.bak_perf5_20261030` / `.bak_perf6_head`、
  `ggml_bridge_vec.cuh.bak_mtcols_20261030`、`prompt_bf16_wmma.cuh.bak_int4bf16_20261027`
