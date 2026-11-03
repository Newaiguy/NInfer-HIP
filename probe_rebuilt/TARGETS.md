# 🎯 目标与参考总纲（TARGETS）—— 本项目的唯一锚点
> **⚠️ 2026-10-03 硬盘故障迁移后重建**（G:\ninfer-hip\probe 目录损坏不可读，本文档从会话记忆重建）
> 配套：`RESUME_20261003.md`（进度/坑/故障）、`PLAN_simt_decode.md`（SIMT 内核计划）。

## 一、项目目标（用户明确，不可动摇）
**把原版 NInfer（CUDA，开源）完整移植到 AMD RX 9070 XT（gfx1201/HIP），实现：**
1. 超越 llama.cpp（同卡同模型实测基线见下）
2. 靠近原版 NInfer 的速度（170-270 t/s，4070Ti/5090 + MTP3）
3. v1.0 发布门槛：decode @100k ≥ 30 t/s（用户早期定的对标门槛）

**不是**：追平 llama.cpp；不是优化我们 15 的细节；是移植 NInfer 的完整架构优势（MTP/KV 量化/内核）到 A 卡。

## 二、对标基线（✅ 全部实证数据 + 来源，2026-10-01 核实）

### 2.1 同一模型 Ternary Bonsai-2-27B（PQ2_0 / PTQ1_0 三元）—— ninfer 引擎 N 卡权威多卡表（用户提供）
| 卡 | 显存/带宽 | decode（tok/s） | prefill（tok/s） |
|---|---|---|---|
| RTX 4090 | 24GB / 1008GB/s | 280-320 | 3500+ |
| RTX 4080 / 4080 Super | 16GB / 716-736GB/s | 210-230 | 2200+ |
| RTX 4070 Ti Super | 16GB / 672GB/s | 180-210 | 1900+ |
| RTX 3090 / 3090Ti | 24GB / 936-1008GB/s | 220-250 | 2600+ |

**修正**：4070TiS = 180-210 t/s（权威表）。

### 2.2 llama.cpp 同卡（9070XT 实测，本机）
| 实现 | decode @100k | 来源 |
|---|---|---|
| llama.cpp HIP（本机, build-hip72, gfx1201） | 49.4（no-MTP）、~76（+MTP） | 本机 llama-bench 2026-10-01 |
| **我们（ninfer-hip 移植）** | **15 → 24.5（SIMT 后）** | 本机实测 |

### 2.3 第二模型线 GSQ-IQ3_S（Qwen3.8-27B，11.29G）
- 模型：`S:\NLP_Qwen\Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp.gguf`（11.29G）
- 本机 llama.cpp HIP 基线：decode 32.8 t/s @32K 长文（`gsq_speed_results_wmma.json`）
- 社区 9070XT：短 ctx 60-70 t/s；长文 20K+ ~39 t/s

## 三、参考开源（重点）
- **原版 NInfer 项目**：[Neroued/ninfer](https://github.com/Neroued/ninfer)（C++20/CUDA）；本机完整副本：`G:\ninfer-hip\shensanshu\ambolio-base`（61.7MB，含 qwen3_6、rk4v4 内核全套）→ **已迁移到 D:\ninfer-hip-migrate\shensanshu**
- **B 站 UP 主 沈三殊（本项目作者）**：B 站合集「本地ai部署的综合优化方案」；BV1dPeB6XE6d/ BV1Kzhq6cEy4/ BV1mvaa6nE2Q 等
- **llama.cpp 生态（9070XT 实战，本机）**：源码 G:\Qwen3-27B-Deploy\llama.cpp + prism-llama + llama-hip-official（git 可重建）；构建 build-hip72/bin；rocWMMA FA：ggml/src/ggml-cuda/fattn-wmma-f16.cu；RDNA4 特化 mmq-config-rdna4.cuh
- **hipfire**（warpfront/hipfire）：手写 HIP 内核 AMD RDNA 引擎，Linux-only，参考 kernel 变体（gfx1201 支持）
- **Prism llama.cpp fork**：Windows HIP 官方支持 Bonsai 三元
- **GSQ/IQ3 社区**：IST-DASLab/GSQ、Qwen3.8-Flash-Next-GSQ-RCO（512-expert MoE，68-84GB 不适合 9070XT）

## 四、差距归因（我们 15/24.5 vs 我们 llama 49.4 vs 原版 170）
| 缺失项 | 影响 | 参考 |
|---|---|---|
| decode attention 内核 | 我们 24.5（SIMT 后）| 原版；llama fattn-vec（SIMT 0.6ms/层） |
| KV rk4v4-e8 未移植 | 带宽/缓存 | ambolio-base kernel.cuh/launch.cu |
| **MLP/GDN 三元 GEMM** | **decode 最大头（43%，64 层）** | 引擎 GEMV 已近探针；剩余对齐优化 ~15-20% |
| MTP 有 bug（v1.1） | 2.5-3× 乘法器 | ambolio-base MTP；评测报告 +16-58% |

## 五、行动计划（双线，更新版）
```
线 A（最高优先）: Bonsai 27B .ninfer 自研移植
 ① SIMT decode ✅ 完成（@100k 24.51, +63% vs wmma）
 ② MLP/GDN 三元 GEMM 对齐探针（剩余 ~15-20%）
 ③ MTP 修复（v1.1, 2.5-3×）
 ④ KV rk4v4 移植
线 B（下一步调研）: GSQ-IQ3_S-mtp 11.29G 压显存+提速（llama.cpp HIP 基线 32.8 t/s@32K 长文）
```
**验证**：Paris + capdiag 逐字、探针 W16/MULTISTEP、llama-bench 对比、MMLU-Pro 抽样。

## 六、关键模型文件（S 盘，非 G 盘，未迁移——换盘后确认 S 盘访问）
- `S:\NLP_Qwen\Ternary-Bonsai-2-27B-PQ2_0.gguf`（6.71G）
- `S:\NLP_Qwen\Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp.gguf`（11.29G）
- `S:\NLP_Qwen\mtp-Qwen3.8-27B-Q4_0.gguf`（1.28G MTdrafter）
- `D:\ninfer-models\ternary_bonsai_27b_v3.ninfer`（9.81G，我们的引擎模型——D 盘本身）