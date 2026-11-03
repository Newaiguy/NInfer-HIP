# dflash2 / q8 ksplit 共享内存陈旧读修复 —— 2026-11-02

## 结论一句话
dflash2 长期"输出垃圾"的根因是 **q8_ksplit_mma 只暂存活跃列，但 MMA 读满整个 tile**，
未暂存的列读到上一次 launch 的残留数据（bf16 解释下可达 1e35/inf）。修好后 dflash2
输出与 AR 逐 token 一致；但它**只有 12.8-14.9 t/s**，是 MTP dw2（75.6）的 1/6，**没有提速价值**。

## 修复（D:\ninfer-hip-migrate\ninfer\src\ops\linear\q8\q8_ksplit_mma.cuh）
1. 非 tiled 分支：launch 开头把 [ActiveCols, kTileCols) 的死列一次性写 0（pre-zero pass，
   每 lane 10 个 bf16 存储），之后每组只暂存活列。
2. tiled 分支：仍用 cp_async_zfill(运行时长度) 按 live_columns 补零。
3. 非 tiled 的存活列恢复 **普通 cp_async<16>**（zfill 的运行时长度参数经实测不是回归原因，
   但保留快路径更稳妥）。

## 影响面
- 11 个 TU 引用该头：attn_input_gemm_splitk / dflash2_attn_input / gdn_input_gemm_splitk /
  linear_add_gemm_splitk / linear_swiglu_gemm_splitk / dflash2_linear_swiglu / pair_gemm_splitk /
  linear_topk(q8, q8_m64) / context_kv_materialize / dynamic_grouped_conv_add_materialized。
  全量重建脚本 `build\_many2.bat`，约 28 分钟（linear_add 单 TU 约 9 分钟）。
- 生产 exe：`build\infer_mini_nordc.exe` = **193,690,112 B**。

## 实测（int4 rk4v4-e8，graph on，--max-new 见括号）
| 臂 | prefill | decode | 备注 |
|---|---|---|---|
| t3kL AR (64) | 858.3 | 35.66 | 三轮 35.73/35.62/35.71 |
| t3kL MTP dw2 (64) | 872.5 | **75.68** | 三轮 75.80/75.47/75.59 |
| t3kL dflash2 d3 (64) | 555.3 | **12.83** | IDS 与 AR 逐 token 相同 ✅ |
| t3kL dflash2 d1 (64) | 559.5 | **14.92** | ✅ |
| 12K MTP dw2 (24) | 868.4 | **55.93** | 修前 52.10 |
| cp32kL MTP dw2 (48) | 805.3 | **59.68** | pre-r6 64.95 |
| cp8km AR (12) | 950.2 | 35.00 | ✅ 7F3K9Q |

## 未解决
- t3kL dw2 从 pre-r6 的 79.15 掉到 75.6（-4.5%）。**已排除 zfill/暂存结构**（恢复普通
  cp_async 后仍是 75.6）。同批 12K dw2 反而 +7.4%（52.1→55.9），cp32kL -8%（65.0→59.7）
  ⇒ 更像接受率/语料相关，而非内核成本。进一步定位需要统计每轮 accepted 数。
- dflash2 若要有价值，必须把 propose/verify 流水线改成批量草稿（当前草稿是逐 token 生成）。
