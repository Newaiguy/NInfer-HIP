# A 项结论：GGUF vector 内核真实带宽（2026-10-27 实测）

## 微基准
- 源码 `D:\ninfer-hip-migrate\probe_rebuilt\bench_vec_wall.cu`
- 构建 `probe_rebuilt\build_bench_vec_wall.py`（两步：hipcc -c → 再 link，.lib 不能与 .cu 同命令行，否则 clang 把 .lib 当源码编译）
- 运行 `probe_rebuilt\run_in_vcenv.py`（必须在 vcvars+ROCm bin 环境里跑，否则 0xC0000135 缺 DLL）
- 抽张量 `probe_rebuilt\run_bench_vec_wall.py` / 大工作集 `probe_rebuilt\run_bench_wall_big.py`

## 关键坑：L2/Infinity Cache 污染
单份 38MB 矩阵 → **900 GB/s（假象）**，因为 gfx1201 的 64MB Infinity Cache 全吃住了。
必须把工作集做到 ≥1GB 才能测到 DRAM。→ 用同一矩阵重复 N 份。

## 真实 DRAM 带宽（cols=1 = decode 口径）
| 矩阵 | 类型 | 大小 | GB/s | % of 640 |
|---|---|---:|---:|---:|
| ffn_down k=17408 ×32 | IQ3_S | 1.23GB | **575.0** | 90% |
| ffn_down k=17408 ×128 | IQ3_S | 4.90GB | **534.2** | 83% |
| ffn_up k=5120 ×32 | IQ3_S | 1.23GB | **528.2** | 83% |
| output.weight k=5120 | Q4_K | 0.72GB | **619.0** | 97% |
| token_embd k=5120 | IQ2_S | 0.41GB | 549.2 | 86% |
| ffn_down k=17408（单份） | Q4_K | 0.05GB | 153.9 | 太小，启动开销主导，无意义 |

→ **IQ3_S 的 GEMV 内核在 DRAM 上跑 528-575 GB/s = 83-90% MBU。内核没有问题，我之前「431 GB/s / 67%」的估算是错的。**

## 由此重构 32K 时间账
11.77GB / 550 GB/s = **21.4ms**（权重路径理论）
实测 32K 每步 33.3ms = 21.4（GEMV）+ **6.0（非 GEMV 小算子/启动/launch 间隙）** + 5.8（attention）
→ **下一主战场不是 GEMV 内核，而是那 6.0ms 的「其他」。**

## 附带发现（对推测解码至关重要）
cols>1 时带宽显著下降（多 token 验证口径）：
| 场景 | cols=1 | cols=4 |
|---|---:|---:|
| IQ3_S k=17408 1.23GB | 575.0 | **269.2** |
| IQ3_S k=17408 4.9GB | 534.2 | **264.7** |
| IQ3_S k=5120 1.23GB | 528.2 | 464.0 |
→ IQ3_S 多列验证变成 **ALU-bound**（i-quant 码本查表），带宽掉到 47%。
→ 推测解码真实收益上限：verify-4 = 11.77GB@269 = 43.8ms vs 4×单步 4×20.5 = 82ms → **仅 1.87×**，与 NInfer 官方 GSQ IQ3_S 的 1.81×/1.93× 完全吻合。这是物理天花板，不是实现问题。
