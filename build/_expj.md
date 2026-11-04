## exp-J：强制占用率（__launch_bounds__ min-blocks）—— 否证（2026-11-04）
- 机理：IQ3_S 热实例 94 VGPR、8 warp/CTA ⇒ 每 SM 约 2 CTA；若压到 3 CTA 可多得 8 个 warp 隐藏访存延迟，把 MLP 从 497 GB/s 推向 arena 实测 575 GB/s。
- 改动：`ggml_bridge_vec.cuh:563` 的 `__launch_bounds__(kVecWarps*32)` 加 `-DNINFER_VEC_LB=N` 第二参（宏门控，默认不变）。
- 实测 1K 中位数：LB=3 → **28.842**、LB=2 → **28.850**，基线 28.823 ⇒ 均中性（±0.03 ms，噪声内）。
- 结论：内核不是占用率/延迟隐藏不足，而是带宽+ALU 混合受限；此维度关闭。
- 回滚：`__launch_bounds__` 宏已从源码移除，工作树复原。
