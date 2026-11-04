## exp-N: 去掉 __launch_bounds__（让编译器自由用寄存器）—— 中性，不采纳

假设：`rows=4` 是 ILP 峰值、`rows=8` −6.4% 是因为寄存器压力，说明寄存器/占用率与 ILP 在打平。`__launch_bounds__(kVecWarps*32)` 只给上限没给 minBlocks，去掉它让编译器可自由用 VGPR 做更深流水。

实现：`ggml_bridge_vec.cuh:566-571` 加 `NINFER_VEC_NOLB` 条件分支去掉 `__launch_bounds__`；只重编 `ops\linear\gguf\ggml_vec_iq3_s.cu` + `-DNINFER_VEC_DEBUG_OFF`。

实测（`build\_expn.py`，`[step-t]` 中位数）：
| 臂 | 基线 | NOLB |
|---|---|---|
| 1K | 28.823-28.885 | 28.844 |
| 8K | 30.03-30.11（decode 33.07-33.39） | 30.00（decode 33.32） |

差 +0.14% / +0.19%，在噪声带内（基线自身在这段漂移 0.2-0.3%）。⇒ **不采纳**；分支保留（默认关闭）。

至此 vec GEMV 的可调维度全部扫完且全部饱和：展开度（2/4/8 → 4 峰）、warp（4/6/8/10/12/16 → 8 峰）、列数、load 合并（Q8B/协作 smem/__ldcs）、占用率（LB 2/3/无 bound）、行流（1/2/4/8）。MLP 16.6 ms / 499 GB/s 是这套「110B IQ3_S 块 + 每 lane 6 条窄 load」结构的硬顶。
