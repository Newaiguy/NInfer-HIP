## exp-E：GEMV 流式（non-temporal）装载 —— 否证（2026-11-04）
- 假设：权重每步只读一次、无复用，用 non-temporal/evict-first 装载可少占 L1/L2、提高有效带宽（MLP 502 GB/s vs arena 575）。
- 改动：`ggml_bridge_vec.cuh` 的 `u32_a2()` 加 `NINFER_VEC_LDCS` 分支，两处 16-bit load 改 `__builtin_nontemporal_load`（`__ldcs` 在该 toolchain 对 `unsigned short` 无重载，编译报 `no matching function for call to '__ldcs'`，这是踩过的坑）。
- 测量（8K tasks_cp8km，--ctx 16384 --max-new 12，各 2 次）：32.9105 / 32.8836 vs 基线 33.35-33.45 ⇒ **−1.4%**。
- 判定：否证，回退。non-temporal 让 MLP 更慢，说明该内核在 RDNA4 上受益于普通装载的缓存路径（可能命中 L2 合并/预取），不要再用 evict-first。
- 回滚：`git checkout -- ninfer/src/ops/linear/gguf/ggml_bridge_vec.cuh` + 重编该 TU + swap + link，exe 190,834,688 B，与基线一致。
