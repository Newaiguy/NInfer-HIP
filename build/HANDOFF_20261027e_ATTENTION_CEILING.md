# HANDOFF 20261027e — attention 固定开销与 IQ3_S 算术上限（原始 decode 触顶）

## 本轮结论（TL;DR）
1. int8 KV 是坏的，且即使正确也不比 bf16 快 → 128K 显存路线被堵死（§1）。
2. 原始 decode 在 IQ3_S 上已接近算术上限：权重路径 470 GB/s 不是访存问题，是 i-quant 解码的整数运算量（§4）。
3. 本轮 3 个尝试（K 预取、16 warp、int8 SIMT）全部否证并已回退，代码恢复到 14:49 的已验证状态。
4. 当前已验证基线：32K = 32.05 t/s（prefill 672）、8K/5642 = 36.72 t/s（prefill 831）。

## §1 int8 KV（Int8Group64）当前不可用
- 32K，tasks_long.txt，gen 20，temp 0：
  - bf16 SIMT：decode 32.27，文本正常。
  - int8 SIMT：decode 27.58，输出乱码（# SUBSTITUTE->[ 后面跟一串乱码汉字）。
  - int8 WMMA：decode 27.61，同样乱码，ids 与 SIMT 共享同一批高位 id 但顺序不同。
- 同速且同坏 → 不是读路径问题，是共享的 append/prefill 写入路径问题。
- 非确定性：同一 prompt 两次运行，int8 一次输出垃圾（含 jvancodesymulbest / !!!!!!!），一次完全正常（python / import base64）。
- 即使正确也不比 bf16 快（32K 27.6 vs 32.3；8K 34.9 vs 36.6）→ attention 不是 KV 带宽受限，字节减半不提速。
- 影响：128K 需要 int8 KV（4.43GB）才能塞进 15.92GiB；现在只能靠 int4 KV（rk4v4-e8），而它同样是坏的（ctx4096 报 [wmma-fallback] storage=7，ctx33792 报 hipErrorLaunchFailure）。

## §2 本轮否证清单（新增 3 条，累计 9 条）
| 尝试 | 结果 | 结论 |
|---|---|---|
| K 行软件预取（bf16 路径，提前一轮发射） | 32.17 vs 基线 32.08 | 无效，已回退 |
| 同上但把 next-K 放到 V 预取之后发射 | 31.64 | 更差，已回退 |
| kSimtThreads 256→512（8→16 warp，Batch 8→16） | 31.18（-2.8%） | 无效，已回退（疑寄存器溢出） |

之前已否证：splits 16/32/64/128 饱和、bf16 KV 4 倍字节几乎不变速、NINFER_SKIP_GEMV 失效、SmallT 不适合 decode。

## §3 attention 真实结构（32K，bf16，步时 31.1ms）
- 边际成本（512→32K，+2.03GB）≈ 508 GB/s —— 流式部分并不差。
- 固定成本 ≈ 2.4ms/step，来源：每 8 key 3 次 __syncthreads（32K 下每 CTA 约 93 次）、softmax 归约只由 tid < QR（6 个）线程串行完成、partial_acc 写入与 reduce。
- 消融数据：NINFER_SKIP_MIXER=1 → 17.35ms（attention+GDN 合计 13.56ms），其中 GDN 6.62ms、attention 6.94ms。

## §4 权重路径 470 GB/s 是算术上限，不是访存问题
- 分解实测（32K）：MLP+lm_head 17.35ms / 8.3GB = 478 GB/s；GDN proj 439；ssm_out 418；attention 边际 508。
- 自然对照实验：output.weight 是 Q4_K（kBlockBytes=144），单独 GEMV 实测 520 GB/s；IQ3_S（kBlockBytes=110）路径只有 470-478。
- 与官方文档一致：S:\NLP_Qwen\iamwavecut-ninfer-all\docs\gguf.md 原文「the i-quants cost more arithmetic per byte than the official Q4/Q5 groups」。
- 曾经的「微基准 575 GB/s」不可作 DRAM 上限依据：单矩阵 <64MB 会命中 64MB Infinity Cache。真实 GEMV 上限 ≈ 520（qt Q4_K 实测）。
- 对齐不是原因（已排除）：warp 的 8 个 lane 覆盖 [0,440) 连续区间（lane_offset = (lane / kPerBlock) * kBlockBytes，IQ3_S 的 kPerBlock=8），warp 级 sector 效率约 98%。
- 因此 kVecWarps(4→8) / kRows(2→4) 调参预期收益很小，本轮未做。

## §5 剩余杠杆（按期望收益排序）
1. MTP / DFlash2 推测解码（1.81× / 1.93×）—— 唯一能突破算术墙的手段。官方同款 GSQ IQ3_S：3090 59.9→108.7→115.6；4090 70.6→146.4→169.4；5090 107.5→221.4→226.5。按 1.81× 折算本机：32K ≈ 58、8K ≈ 66。当前被转换器堵死（--spec mtp|dflash|dflash2 全报 missing component；artifact 的 components 只有 ["text"]，provenance 指向无 -mtp 后缀的 GGUF）。
2. attention 去 barrier 重写（每 warp 独立在线 softmax、只在结尾合并）—— 预期省 ~1.3ms → 32K ≈ 33.5 t/s。工作量大、需 token id 对拍。
3. 换更算术友好的量化（Q4_K 级别 520 GB/s）—— 与用户「不掉质量」的约束冲突，需用户决策。
4. int4 KV 修复（256K 的必要条件）—— 是缺陷修复，不是提速项。

## §6 当前构建状态（可信基线）
- exe：D:\ninfer-hip-migrate\build\ninfer_mini_nordc.exe，191,205,376 B。
- 改动的源文件均已回退到 14:49 状态：decode_t1_simt.cuh（kSimtThreads=256 / kSimtBatch=8）、decode_t1_wmma_launch.cu（if ((simt_on && !KInt8) || KFp8)）。
- 复现命令：
    $env:PYTHONIOENCODING=  'utf-8'
    python probe_rebuilt/run_capture.py build/ninfer_mini_nordc.exe E:\ninfer-models\qwen3_8_27b_gsq_iq3s.ninfer --tasks tasks_long.txt --ctx 32768 --max-new 20 --kv bf16
- 本轮实测：32K finish=1 prompt=31483 gen=19 prefill=672.037 decode=32.0528；8K prompt=5642 gen=31 prefill=830.579 decode=36.7201。
- 8K bf16 token ids 对拍基准：40 5125 279 1156 369 9859 728 310 2962 264 10125 11 694 353 1144 310 381 16097 13 6558 728 1353 506 1092 579 1602 4439 13 561 1156 369 9859

## §7 构建/验证纪律（必读）
- compile_one.py 永远 exit 0；只有 obj 的 mtime 变化 + exe 含目标字符串才算成功。
- hipcc 失败可能只输出警告、无 error 文本（clang ICE）。
- 链接前必须 Stop-Process ninfer_mini_nordc，否则 permission denied。
- 跑基准必须设 PYTHONIOENCODING=utf-8，否则输出被 GBK 异常吞掉且 rc=0。
- 两个基准 job 不能并行（抢 GPU）。
- 源码树是 ninfer（带 n）；本项目非 git 仓库，改动前自行 .bak_<tag>。
