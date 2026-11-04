## exp-K：1K 阶段 GDN/mixer 拆分 + bf16 o_proj 调度调优（2026-11-04）
### GDN/mixer 归因（step-t 中位数，59 轮，1K tasks_long）
| 变体 | med ms | 派生 |
|---|---|---|
| full | 28.743 | — |
| skipGDNPROJ | 24.047 | GDN qkv/z 投影+conv = **4.70 ms** |
| skipGDN | 28.690 | GDN recurrent ≈ **0.05 ms** |
| skipGDNCTL | 28.506 | GDN 控制流 ≈ **0.24 ms** |
| skipMIXER | 18.497 | mixer 合计 = **10.25 ms** |
⇒ mixer 内除去 proj/conv/recurrent/ctl ≈ **5.26 ms**，为 attention 层 bf16 qkv 投影 + 各层 o_proj（`bf16_linear_add_decode` / `bf16_attn_input_decode`）之和。

### bf16 o_proj 调度调优 —— 否证
- 定位：`ninfer/src/ops/linear_add/bf16/bf16_linear_add_decode.cu:28-31`，`Bf16Geometry<5120,6144>` + `Bf16GemvSchedule<8,2,2,8,4,Direct,Default,RowSwizzled,1,2,1,1>`；参数序见 `bf16_config.h:35-38` = <WarpsPerCta, WarpsPerRow, RowsPerWarp, ValuesPerLane, AccumulatorChains, ActivationAccess, WeightCache, PhaseOrder, PhaseStride, PrefetchDepth, PhaseUnroll, MinBlocksPerSm>。
- 实测 1K 中位数：基线 **28.814**；`PhaseUnroll 1→4` = **28.808**；`ValuesPerLane 8→16 + AccumulatorChains 4→8` = **28.793** ⇒ **均中性（±0.02 ms）**。
- 结论：bf16 投影内核也已带宽饱和（16B 装载 + 2 层预取已足够）；该 5.26 ms 无可调空间。
- 回滚：`bf16_linear_add_decode.cu` 已还原（脚本 `build\_bf16tune.py` 逐变体改写后恢复原文），exe 重编为默认配置。
