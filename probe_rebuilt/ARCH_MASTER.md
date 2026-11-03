# NInfer→HIP 移植 · 整体架构设计（ARCH_MASTER，2026-10-07）

> 输入：原项目分析 `ARCH_ORIGINAL_PROJECT.md`、社区对标 `ARCH_COMMUNITY_BENCHMARK.md`、AMD 硬件研究 `ARCH_AMD_GFX12.md`、实测基线 `ARCH_REVIEW_BASELINE.md`。
> 目标：decode @100k ≥30 t/s（生死线，no-MTP）+ prefill ≥1000 t/s。本文件是执行总纲，替代单点打补丁。

---

## 一、一句话总纲

**decode 是带宽问题，prefill 是算力问题；两者的共性瓶颈都是"内核没把 DRAM/矩阵单元用满"，而不是缺投机、缺量化、缺特性。** 追 30 t/s 的主线 = 把 bandwidth 效率从 ~26-48% 修到 ≥67%（decode），把矩阵吞吐从 ~35 TFLOPS 校准到可验证的真值（prefill）。

## 二、物理账（不变的事实，所有决策的锚）

| 项 | 值 | 依据 |
|---|---|---|
| DRAM 带宽 | 614.8 GB/s（实测 95.5%）| 探针 |
| 权重/步（t2 三元）| 7.2 GB | 2.125bit |
| KV/步（bf16，16 FA 层 @100k）| 6.55 GB | 实测 |
| 每步合计 | 13.75 GB → 22.4ms → **44.6 t/s 上限** | 物理 |
| KV q8 后 | 10.48 GB → 58.8 t/s 上限 | +31% |
| 30 t/s 所需效率 | 67%（bf16 KV）/ 51%（q8）| 物理 |
| llama.cpp 同卡同模型 | **49.4 t/s no-MTP** | 本地实测，就是"可行"铁证 |
| 矩阵峰值（官方）| FP16 195 / FP8 389 / INT8 389 TFLOPS | AMD 官方 |
| 矩阵峰值（实测）| 35 TFLOPS（= 官方 18%，待校准）| 反量化+碎片开销 |
| 社区 prefill | 1500+ t/s（vllm-radiance）/ 1000-1100（llama.cpp）| 调研 |

## 三、差距定位（三份报告合一的结论）

### 3.1 decode 差距（11.8-21.4 vs 44.6 上限）
- **attention 内核读 KV 效率 ~18-27%**（@100k 每步 ~60ms vs 理论 10.65ms）：head_dim 256×4kv 布局没吃满 cache line、int8 K 反量化 4× 冗余、split 组织
- **三元 GEMV 效率 ~30-47%**（llama.cpp 80-100%）：R8W1 深加载 ILP 设计没搬全、ACO 冗余 wait
- **launch/调度 ~5-10ms/步**：recurrent GDN 已 -46%，继续单内核化
- 结论：2-4× 差距 = 三个环节都没把 DRAM 用满，非"多读字节"

### 3.2 prefill 差距（250-390 vs 社区 1500+）
- **矩阵吞吐 35 vs 195 TFLOPS（官方 18%）**：反量化+碎片构建指令与 WMMA 周期同量级；decode N=1 时 tile 利用率 6%
- **attention O(T²) 未 flash 化**：@100k prefill 的 attn 段 197→1163ms/chunk 暴涨
- **GDN chunked launch 风暴**：recurrent 已 -46%
- 结论：prefill 主战场 = 矩阵单元吞吐（需先校准）+ attention flash 化

### 3.3 必须复核的旧结论（AMD 报告重大发现）—— ①② 已实测定论（B20）
1. ~~**"gfx1201 无 int8/fp8 WMMA" 存疑**~~ ❌ **已实锤：硬件支持**。Clang 的 `iu8/fp8/bf8/iu4` gfx12 内置全编译+运行+数值 PASS（`bench_wmma_i8_fp8_gfx12.cu`）。`mma_s8=trap` = 移植层无 CUDA 语义，非硬件。→ int8-KV QK 可走原生 i8（QK MMA 减半）、三元 GEMM 可评估 INT8 中间格式。
2. ~~**"35 TFLOPS = WMMA 峰值" 口径错**~~ ❌ **已实测：矩阵单元 163.6 TFLOPS（满占用纯 WMMA），流式 bf16（零反量化）39.2 ≈ 引擎 35**（`bench_bf16_gemm_calib.cu`）。墙 = 权重→碎片加载管线（宽位合并读 + LDS + 双 K 融合可解），不是矩阵单元、不是反量化。
3. **gfx1201 无 cp.async**：软件流水 num_stages=2 上限，别学 CUDA 深流水。
4. **decode 用 wave64 GEMV 而非 WMMA**：N=1 时 WMMA tile 只有 1/16 列有效。

---

## 四、架构设计（按物理账排序的主线）

### P0-1【decode attention 满带宽读 KV】← 单点收益最大
**现状**：decode_t1_wmma（bf16 加宽版）@100k ~74ms/step attention，效率 ~18%。
**目标**：≥70% 效率（~15ms），单项 11.8→~25 t/s。
**设计**：
1. 读 KV 布局对齐：4 kv head × head_dim 256 按 cache line（128B）满宽读；参考 llama.cpp fattn-vec / flash-decode
2. **消除 int8 K 反量化 4× 冗余**：K tile 一次性反量化进 smem 共享（bf16 加宽），各 warp 复用——现在每个 warp 对同一 K 块重复反量化
3. GQA 特化：24q/4kv 的 GroupSize=6，只算 6 行/head 有效（现状 warp0 干活，4× 浪费）
4. 用拆分内存计数器 s_waitcnt loadcnt（非全量等待）做软件流水
5. 权重读 streaming cache hint（th 位），不污染 L2/Infinity

### P0-2【int8 decode 长上下文 NaN 修复 + KV q8 落地】
**现状**：int8 decode @92k 正常、@97k NaN（阈值定位中，bf16 无此问题）。KV 减半是 30 线的保险（67%→51% 所需效率）。
**设计**：二分定位后修根因（怀疑 split 边界/smem 越界/量化误差累积三选一，用 rocprofv2 定位）。

### P1【decode GEMV 对齐 llama.cpp mmq / 原项目 R8W1】
**现状**：三元 GEMV 30-47% 效率。
**目标**：≥70%（-10ms/步）。
**设计**：
1. 照原项目 R8W1：每行一 warp、静态所有权、40-136 独立 16B 组加载在飞行（`t2_rowsplit_gemv.cuh:34-88` 注释是设计圣经）
2. 照 llama.cpp mmq-config-rdna4：128/256 行 cache-line 对齐 tile + MMQ_ITER_K 主循环 + 2-bit 解码放 LDS→寄存器阶段
3. **wave64 专编**：decode GEMV 用 wave64（gfx1201 上 DMMV wave64 实测更优），与 WMMA 内核分编译单元
4. 用 rocprofv2 查 ACO 冗余 s_waitcnt（#21043 同款清单）

### P2-1【矩阵吞吐校准探针】（prefill 最大杠杆的前置）
写最小纯 bf16 WMMA GEMM（M=34816, N=512, K=5120，直接 bf16 输入不经反量化，wave32，覆盖 64 CU），rocprofv2 测真实时钟+指令：
- 若 100+ TFLOPS → 矩阵单元没问题，瓶颈在反量化管线 → 按 GPUOpen wide-K 双 K 融合模板重做三元 GEMM
- 若仍 ~35 → occupancy/时钟/launch 问题

### P2-2【复核 int8/fp8 WMMA 结论】（影响量化路径全局）
用 `__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12` 写最小探针，验证 i8 路径通不通：
- 若通 → int8-KV QK 可走原生 i8 WMMA（不用 bf16 加宽，QK MMA 数减半）；三元 GEMM 可评估 INT8 中间格式
- 若 trap 确认 → 维持 bf16 加宽，但记录结论为"移植层限制"而非"硬件不支持"

### P2-3【prefill attention flash 化】
mixer-attn O(T²) 是 @100k prefill 大坑（197→1163ms/chunk）。对齐 llama.cpp fattn-mma-f16 / WMMA FA。

### P3【MTP 修复】
底数到 30 后才有意义（放大器）。修 v1.1 round bug。

---

## 五、系统层（免费午餐，先做）
1. **关 GPU ECC**：`amdgpu.ras_enable=0`，+~10% 带宽（推理可接受 bit-flip）
2. **power state 用 profile_standard/auto，别用 peak**：peak 反而 -23%
3. 确认 SMU/内核版本匹配（避免锁 2.2G 时钟）
4. ASPM 对 GPU 内 DRAM 无影响，别折腾

## 六、编译/工具规范
- WMMA 内核（wave32）与 GEMV 内核（wave64）**分编译单元**（LLVM 不能混 wave 大小）
- 软件流水 num_stages=2 + VGPR 双缓冲 + s_waitcnt loadcnt
- rocprofv2 --kernel-trace 拿 kernel ns；Navi 计数前设 profile_standard
- gfx12 WMMA lane 映射文档缺口 → 参考 CK 源码 wmma_gemm.hpp（ROCm#6025）

## 七、执行顺序（先做通一个再下一个）
1. **P0-1 attn 满宽读**（decode 25 t/s 的保证，~2-3 天）
2. **P2-2 int8/fp8 WMMA 复核**（半天，影响量化全局）
3. **P2-1 校准探针**（半天，prefill 决策依据）
4. **P0-2 int8 NaN 修复**（正确性，1 天）
5. **P1 GEMV 对齐**（decode 30 线补全）
6. P2-3 prefill attention flash 化（prefill 1000+ 的主要来源）
7. P3 MTP（放大器）

**预期账（P0+P1 完成后）**：attn 80%（15ms）+ GEMV 80%（14.6ms）+ launch 3ms ≈ 33ms/步 → **30+ t/s（bf16）**；叠 KV q8 → ~45 t/s。**生死线在 P0+P1 内可达，不需要投机。**

## 八、已证明是死路（勿再碰）
- LUT / 双组循环 / 8 行 CTA 微优化（收益被带宽效率掩盖）
- 用 TFLOPS 追 decode（decode 是带宽瓶颈，算力利用率 <2%）
- 学 CUDA 深流水 cp.async（gfx1201 无此指令）
- int8 decode 当前路径（反量化冗余未消除前是负收益）
