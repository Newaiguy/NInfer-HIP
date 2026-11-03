# 计划：SIMT decode attention 内核（已达成 + 下一步）

> 2026-10-06 制定，2026-10-03 硬盘故障后重建。目标：换掉 bf16 wmma 大 CTA 布局，
> 改为 SIMT 点积（对齐 llama fattn-vec 布局）+ KV 直读，从 @100k 15 → 30+ t/s。

## 0. 关键事实（已确认）
- **llama.cpp decode attention 走 SIMT vec 内核（fattn-vec.cuh），不是 wmma/rocWMMA**
  - `fattn-wmma-f16.cu` 标 "Old and deprecated"；`fattn.cu` D=256 decode → BEST_FATTN_KERNEL_VEC
  - nov llama 同卡 @100k 49.4 t/s 来自 SIMT vec
- 我们 wmma 内核结构性弱点：16 行只算 6 行（37% 利用）、大 CTA 串行 tiles、每 key staging 开销

## 1. 达成（SIMT decode 集成）
| 版本 | @100k | vs wmma |
|---|---|---|
| wmma（bf16） | 15 | 基准 |
| SIMT 单 q 行 | 20.39 | +36% |
| **SIMT 双 q 行** | **24.51** | **+63%** |
| SIMT q4_0 | 18.34 | （反量化拖累）|

- 引擎内核：`decode_t1_simt.cuh`（模板 Geometry/CacheInput/KFp16/KQ4）+ decode_t1_wmma_launch.cu SIMT 分支
- gate：`NINFER_ATTN_SIMT=1`；grid.x = q_heads/2（每 CTA 2 q 行共享 kv_head 的 K/V）
- 参数扫描收敛：QR=2 + batch 4 + 每批 3 sync + 默认 splits + bf16 最优（见 RESUME）
- 踩坑：host 解引用 device 指针挂死；padding s=-inf；删 sync 竞态灾难

## 2. 下一步（评估过的余量）
1. **MLP/GDN 三元 GEMM 对齐探针**（剩余最大头，~15-20%）
   - 实测：prof-decode @32k mlp 19.2ms/step（64 层）、gdn 12.1、attn 11.9
   - 单层 GEMV：gate_up 34816x5120 引擎 0.127 vs 探针 0.093（-27%）；down 5120x17408 0.096 vs 0.081（-16%）
   - 对齐收益：decode @32k 44.2 → ~39ms（+13%）；@100k 24.5 → ~28-29（接近 30！）
   - 参考：`ops/linear/ternary/ternary_rowsplit_gemm.cu` + `bench_decode_gemv.cu` 探针
2. **MTP 修复**（v1.1，2.5-3× 直接跨过 30）
3. **KV rk4v4 移植**（ambolio-base 对照）
4. 4 q 行/CTA 需改 GroupSize 分派（QR=6 寄存器溢出不可行）

## 3. 参考
- llama fattn-vec.cuh（SIMT 布局：CTA=1 q 列×1 head、Q 进寄存器、每线程一个 key 点积、在线 softmax、V 直读）
- `decode_attention_gemv.cuh`（原引擎 SIMT GEMV，两遍：QK + softmax + PV 重读 V）
- 我们的 batch kernel：1024 行，4 warp/批 4 key、warp shfl reduce、s_batch[QR][4] 共享

## 4. 风险
- MLP 对齐收益有限（~15-20%）；要冲 30 需组合（GEMV 对齐 + GDN 浅并行或 MTP）
- SIMT 参数已收敛，继续磨收益枯竭