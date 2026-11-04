## exp-G：graph 不对称 + vec 内核 VGPR 完全一致（2026-11-04）
- `--no-cuda-graph` 下的每轮中位数（1K，59 轮）：old6 **26.41**（graph 27.01，图回放反而慢 0.6 ms）；当前 **28.78**（graph 28.80，图无影响）。⇒ **缺口在图模式 1.79 ms、直发模式 2.37 ms**，图不是缺口来源，且两版对图的敏感方向不同。
- 无图归因（同法）：MLP 15.81 vs 16.67（**+0.86**）、mixer 9.40 vs 10.27（+0.87）、其余 1.57 vs 1.70。MLP 绝对带宽 **old6 524 GB/s vs 当前 497 GB/s**（8.28 GB / 15.81 或 16.67 ms）。
- **VGPR 取证（新脚本 `build\_vecvgpr.py`）**：直接从 code object 的 AMDGPU metadata 读 `.num_vgpr`（msgpack key `\xa9.num_vgpr` 后一字节），两 exe 各 15 个 `vec6kernel` 实例（type/T/Fused/KS 组合），**VGPR 逐一完全相同，0 个差异**。⇒ 不存在占用率/寄存器压力差异，MLP 的 3-5% 不能用寄存器解释。
- 剩余解释只剩：权重基址/L2 组冲突、或每轮内核数（launch 数）差异。下一步：给 arena 权重基址加偏移做 A/B（若 MLP 时间随基址变化即证实 L2 别名）。
