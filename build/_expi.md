## exp-I：down 投影 slice unroll 4 —— 否证（精确指标，2026-11-04）
- 机理假设：KS=17408 的 down 投影走 `kSlices=17 > 8` 的兜底分支，`#pragma unroll 2`（`ggml_bridge_vec.cuh:647-654`），而 up/gate 的 KS=5120（kSlices=5）是全展开——认为 down 的 ILP 不足。
- 实测 1K 中位数：`-DNINFER_SLICE_U4` = **29.148** vs 基线 **28.823**（+0.33 ms，更慢）。⇒ 否证；深展开抬高寄存器压力，压低占用率，与早先 -1.5% 的结论一致。
- 结论：vec GEMV 的展开度、warp 数、列数、load 合并四个维度全部饱和，MLP 16.6 ms / 497 GB/s 是当前内核的本地最优。继续提速必须换结构（int8 激活路径或 MLP/GDN 发射流水），不是调参。
- 回滚：源码未改（全部通过 `-D` 宏），exe 已用默认参数重编恢复（28.82）。
