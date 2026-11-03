# 社区对标分析：为什么我们 decode @100k 只有 12-21 t/s，而社区 49 t/s（llama.cpp）/ 30-80 t/s（vllm-radiance）

> 日期：2026-10 ｜ 本机：RX 9070 XT（gfx1201/Navi48，探针实测带宽 614.8 GB/s = 标称 644.6 的 95.5%）
> 数据底账：`ARCH_REVIEW_BASELINE.md`（本机实测）+ `TARGETS.md`（对标表）+ `R9700-两视频-调研汇总.md`（社区全景）+ 本次网络搜索。
> 用途：回答"差距在哪、为什么差一个数量级、架构上怎么追 30 t/s 生死线"。

---

## TL;DR（30 秒结论）

1. **decode 差距几乎 100% 在"带宽效率"，不在"每步读多少字节"**。llama.cpp 与我们在同一模型上每步读的字节量级相同（7.2G 权重 + KV），但它用 80-100% 的 DRAM 效率读完，我们只用 26-48%。llama.cpp 的 49.4 t/s **没有投机、没有魔法，纯粹是三元权重（6.71G）+ KV 量化 + GEMV/attn 内核吃满带宽**。
2. **vllm-radiance 的"80-200 t/s" = 30-33 t/s 底数 × MTP/投机放大器 2.5-4×**。UP 自述"这卡基础 decode 只有 30 多 t/s（带宽硬伤），全靠投机"。底数 30 多就是 q4 权重 + ~73-84% 带宽效率的产物。
3. **我们 11.8-21.4 t/s 的 2-4× 差距分解（@100k，估算）**：attention 内核读 KV 效率 ~18%（占步时大头）+ 三元 GEMV ~47% + launch 开销。物理上限 44.6 t/s（bf16 KV）下，我们每步 85ms vs 物理 22.4ms，浪费 ~62ms 在两个内核的带宽利用率上。
4. **30 t/s 生死线物理可达**：llama.cpp 同卡同模型（三元 + q8 KV）实测 49.4 t/s 就是铁证；我们只需把总带宽效率从 26% 提到 ≥51%（KV q8 后每步 10.48G ÷ 33ms = 317 GB/s）。不需要投机也能过线；投机是过线后的放大器。
5. **prefill 差距（254-390 vs 社区 1500+ t/s）在算力路径**：社区 1500 t/s ≈ 81 TFLOPS 有效（27B dense ≈ 54 GFLOP/token）；我们 254-390 t/s ≈ 13.7-21 TFLOPS。AMD 官方标称 9070XT **FP16 Matrix 195 TFLOPS / FP8 Matrix 389 TFLOPS**——我们"35 TFLOPS 已跑满 WMMA 峰值"的说法与官方数字差 5.5-11×，**要么探针口径不同，要么还有 5× 以上余量，必须复核**。prefill 差在：①精度路径（bf16 WMMA vs 社区 FP8/MXFP4 走 389 硬件）；②attention O(T²) 未 flash 化；③GDN chunked launch 风暴。

---

## 0. 统一底账（所有结论的锚）

### 0.1 物理上限（带宽账，@100k，bf16 KV）

| 项 | 每步字节 | 说明 |
|---|---|---|
| 三元权重（t2） | 7.2 GB | 2bit 打包，含 embedding |
| KV（bf16，16 full-attn 层） | 6.55 GB | @100k，本机实测口径 |
| 每步合计 | 13.75 GB | ÷ 614.8 GB/s = **22.4 ms → 44.6 t/s 物理上限** |
| KV 改 q8 后 | 10.48 GB | 上限 **58.8 t/s**（+31%） |
| 30 t/s 所需效率 | — | 13.75G÷33.3ms = 413 GB/s = **67%**；KV q8 后 10.48G÷33.3ms = 315 GB/s = **51%** |

### 0.2 社区全景（全部带来源）

| 引擎 / 配置 | decode（no 投机） | decode（投机） | prefill | 来源 |
|---|---|---|---|---|
| llama.cpp HIP 本机（Bonsai-2-27B PQ2_0，@100k） | **49.4 t/s** | ~76（MTP） | — | TARGETS.md（本机 llama-bench） |
| llama.cpp 本机（Qwen3.8-27B GSQ-IQ3_S 11.29G，@32k） | 32.8 t/s | — | — | TARGETS.md |
| llama.cpp 社区 27B Q4_K_M 单卡 | 30-41 t/s | MTP 只有 36 | ~1000-1100 t/s | R9700 调研汇总 §2 |
| llama.cpp 社区 R9700 27B dense（AMDVLK+ASPM） | 33.2 t/s（15.58 GB/token，517 GB/s，**81% 带宽**） | — | — | [llama.cpp #21043](https://github.com/ggml-org/llama.cpp/discussions/21043) |
| llama.cpp 社区 R9700 27B dense（RADV+ASPM） | 32.5 t/s（506 GB/s，**79%**） | — | — | [llama.cpp #21043](https://github.com/ggml-org/llama.cpp/discussions/21043) |
| vllm-radiance 0.9.3（R9700，int4-AutoRound + DFlash2 + R4D + fp8 KV） | 底数 ~30 多（UP 自述） | 单路峰值 80-150+；Niao 双路整任务平均 52.4/54.6，聚合 103.58 | **1567-1763 t/s** | R9700 调研汇总 §2（UP 回复 + Niao 复现报告） |
| vllm-radiance（Alex Miller，Q8_0→radiance 全流程） | 29.7（llama.cpp gfx1201 tensor split） | **184.9** | 3948（双卡，单卡 ~1974） | [Alex K. Miller 博客](https://alexkmiller.com/blog/2026/09/07/dual-r9700-llama-cpp-and-vllm.html) |
| vLLM FP8 TP=2（R9700×2，Puget） | 156.2 tok/s（聚合） | 320.2（+MTP 聚合） | — | [Puget Systems](https://www.pugetsystems.com/labs/articles/amd-radeon-ai-pro-r9700-dual-gpu-ai-inference-performance) |
| HN 社区共识（单 R9700，Qwen3.8-27B q4_k_xl） | **最大 33 t/s**（无 MTP 上限） | 4×R9700 TP+MTP 单路 80 | — | [HN 讨论](https://news.ycombinator.com/item?id=49596054) |
| **我们（ninfer-hip 移植）** | **11.8-21.4 t/s @100k** | MTP 有 bug | **250-390 t/s**（bf16 393s / int8 846s @100k） | ARCH_REVIEW_BASELINE.md |

### 0.3 关键交叉验证（证明"带宽是 decode 唯一主变量"）

- llama.cpp 本机两个模型：Bonsai 6.71G → 49.4 t/s；GSQ-IQ3_S 11.29G → 32.8 t/s。**t/s 与权重字节数严格反比**（49.4/32.8 = 1.51 ≈ 11.29/6.71 = 1.68），说明 llama.cpp 的 GEMV 在两种模型上效率一致（~66-100% 区间，取决于 KV 量化档）。我们的引擎同样带宽受限，只是效率只有它的 1/3-1/2。

---

## A. 解码差距根源（重点）

### A1. llama.cpp 的 49.4 t/s（no-MTP）是怎么达到的？

**答案：没有任何投机，每步字节不比我们少多少，纯粹是带宽效率。**

1. **模型本身小**：跑的是 Ternary-Bonsai-2-27B PQ2_0（6.71G），三元 2bit 权重只有 Q4（15.58G）的 43%、bf16（27G）的 25%。这是"权重小"，不是引擎魔法。
2. **KV 被压缩**：@100k 若 KV 走 q8（3.28G），每步 6.71+3.28 = 9.99G → 上限 61.6 t/s，49.4 = **80% 带宽效率**；即使 KV f16（6.55G，每步 13.26G → 上限 46.4 t/s），49.4 也已顶到上限附近。两个口径下 llama.cpp 都把 DRAM 用到了 **80-100%**。
3. **社区独立复现完全一致**：[#21043](https://github.com/ggml-org/llama.cpp/discussions/21043) 实测 27B dense Q4（15.58 GB/token）在 R9700 上 AMDVLK 33.2 t/s = 517 GB/s = **81% 带宽利用率**；RADV 32.5 t/s = 79%。剩下 17-20% 差距来自 ACO 编译器冗余（31 个 s_wait_kmcnt/Q4K GEMV shader）、cache line 浪费（Q4K 144B 块落 192B cache line）。
4. **无投机**：TARGETS 明写 no-MTP 49.4；加 MTP 才到 ~76（×1.54）。投机不是 49.4 的来源。

> 一句话：**llama.cpp 49.4 = 2bit 权重（6.71G）+ KV 量化（可选）+ GEMV/attn 内核 80-100% 带宽效率。** 它没有让"每步带宽 < 13.75G"的魔法——三元权重天然就小；有魔法的是"同样读这些字节，它只用 80-100% 效率的时间"。

### A2. vllm-radiance 的"80-200 t/s"：底数 30 多，投机放大

- **底数**：UP 在评论区亲口标定——"这卡基础 decode 只有 30 多 t/s（带宽硬伤），全靠投机解码上去；80/159 都是峰值不是平均"（R9700 调研汇总 §2.1）。HN 上社区独立推算一致：[pyrolistical](https://news.ycombinator.com/item?id=49596054) "单 R9700、Qwen3.8-27B q4_k_xl，无 MTP 最大 tg/s = 33"。q4_k_xl 15.58G → 615/15.58 = 39.5 t/s 上限，33 = **84% 带宽效率**。
- **放大器**：MTP/DFlash2 每步验证多个草稿 token。Niao 复现：草稿 200+ t/s、接受率 60-70%、日志峰值 Accepted 105/Avg 125.5、整任务平均 52.4（双路）、单路峰值 80+（R9700 调研汇总 §2.1）。
- **结论**：radiance 的 80-200 t/s = **30-33 底数 × 2.5-4× 投机有效放大**。它没有把 decode 底数推过带宽墙——没有任何引擎能推过 44.6-58.8 t/s（本机模型+带宽）这条物理线，除非换模型（更小/更低 bit）或换卡（更高带宽）。

### A3. 我们 11.8-21.4 t/s vs 物理上限 44.6 t/s：差距在哪一步

@100k 代表值 11.76 t/s → **每步 85 ms**，物理 22.4 ms，浪费 ~62 ms。按本机探针分解估算：

| 环节 | 理论（满带宽） | 实测/估算 | 效率 | 占步时 |
|---|---|---|---|---|
| attention（读 KV 6.55G） | 10.65 ms | **~40-60 ms** | **~18-27%** | ~50-70% |
| MLP/GDN 三元 GEMV（读权重 7.2G） | 11.7 ms | **~25-40 ms** | **~30-47%** | ~30-40% |
| launch/调度（64 层 × 2-3 内核） | ~0 | ~5-10 ms | — | ~10% |

（@2k 探针硬数据：attn 8.5ms + gdn 10.7ms + mlp ~30ms = 49.6ms/步，mlp 效率仅 39%；@100k 时 attn 按 O(T) 读 KV 增长。数字为区间估算，需用 rocprof 复核。）

**差距在 attention 内核和 GEMV 内核，不在调度主因（调度是次要项）**。判断依据：

1. **attention 是最差环节**：读 6.55G 只需 10.65ms，却花 40-60ms。可能的机制：非满宽读（head_dim 256 的 4kv 头布局没按 cache line 对齐）、int8 K 反量化冗余 4×（[ARCH_REVIEW_BASELINE §四.3](ARCH_REVIEW_BASELINE.md) 已确认）、未用 flash-decode 分块、L2 完全没用上。
2. **GEMV 效率 ~30-47%，llama.cpp 80-100%**：同样的三元权重，差距 2-3×。llama.cpp 的 mmvq 是多年打磨的单发内核；#21043 还给了编译器侧证据（ACO 冗余 wait、cache line 浪费），我们这边大概率有同类问题且更严重。
3. **launch 风暴已部分修复**：GDN recurrent 比 chunked 快 46%（[ARCH_REVIEW_BASELINE §四.3](ARCH_REVIEW_BASELINE.md)），说明 launch 开销确实存在且方向正确，但它不是 62ms 浪费的主要来源。

> 结论：**2-4× 差距 = attention（~18-27% 效率）× GEMV（~30-47% 效率）× 少量 launch 开销。** 三个环节全都没把 DRAM 用满，而不是任何环节"多读了字节"。

### A4. 30 t/s 生死线：物理可达，且被 llama.cpp 直接证明

- **判据**：9070 XT 单卡 no-MTP decode 的现实上限（本模型）：
  - KV bf16：44.6 t/s 物理；**现实可达 30-40 t/s**（= 67-90% 效率）
  - KV q8：58.8 t/s 物理；现实可达 40-50 t/s
  - llama.cpp 实测 49.4 t/s（本机同卡同模型）就是"这个硬件+这个模型+no 投机"的**现实上限铁证**。Q4 档位（15.58G）社区上限 30-41 t/s 同样吻合（30 = 84% 效率）。
- **我们追 30 t/s 需要什么**：总带宽效率 ≥ 67%（bf16 KV）或 ≥ 51%（q8 KV）。当前 26-48%。**把 attention 修到 70%+ 效率（60ms→15ms）+ GEMV 修到 70%**，30 t/s 不需要 KV 量化、不需要投机就能达成；KV q8 是叠加的保险（+31% 上限）。
- **不要被"80-200 t/s"误导**：那是投机放大后的有效吞吐，物理底数仍是 30-33 t/s。我们的 MTP 修好后同样能放大底数 2.5-3×，但底数必须先到 30 附近，放大器才有意义（11.8×3 = 35 勉强过线，且 MTP 验证本身也要读权重，效率不修放大器也受限）。

---

## B. prefill 差距根源

### B1. 社区 1500 t/s 对 27B 意味着什么

- **每 token 算力**：27B dense ≈ 2×27e9 = **54 GFLOP/token**（前向乘加）。
- **社区 1500 t/s = 81 TFLOPS 有效**；radiance 实测 1567-1763 t/s = 85-95 TFLOPS；llama.cpp 27B Q4 ~1000-1100 t/s = 54-59 TFLOPS。
- **每 token 字节**：prefill 是 GEMM，权重被所有 token 复用，DRAM 只读一遍 → 带宽不是 prefill 瓶颈（10k prompt 读 14G 权重摊销 = 1.4MB/token，1500 t/s 也只有 ~2 GB/s）。**prefill 是纯算力（TFLOPS）问题**，和 decode 的带宽问题完全不同的物理。
- 我们 250-390 t/s = **13.7-21 TFLOPS 有效**（含 attention 拖累；MLP 段约 35 TFLOPS）。差社区 **4-6×**。

### B2. 三元 GEMM "跑满 35 TFLOPS" 与社区 5× 差距——必须复核的疑点

**AMD 官方规格（RX 9070 XT）**：[FP16 Matrix 195 TFLOPS、FP8 Matrix 389 TFLOPS（E5M2/E4M3）、INT8 389 TOPS、结构化稀疏翻倍](https://www.amd.com/en/products/graphics/desktops/radeon/9000-series/amd-radeon-rx-9070xt.html)。

- 我们宣称"三元 GEMM 已跑满 WMMA2 峰值 35 TFLOPS"（[ARCH_REVIEW_BASELINE §四.2](ARCH_REVIEW_BASELINE.md)）——**这只相当于官方 FP16 Matrix 的 18%、FP8 的 9%**。二者必居其一：
  - (a) 探针口径不同（例如只算了非零 MAC、或单指令理论吞吐、或 bf16 数据被编译器降级走非矩阵路径）→ 需重测；
  - (b) 我们确实只拿到 18% 的 WMMA 吞吐 → **还有 5.5-11× 的 GEMM 余量**，这是 prefill 最大的单点空间。
- **社区怎么更高的**：
  1. **精度路径**：llama.cpp 走 fp16 WMMA 反量化 Q4（195 硬件 × 30-40% = 58-78 TFLOPS，与 1000-1100 t/s 完全自洽）；vllm-radiance 走 **FP8/MXFP4 原生 WMMA（389 硬件）**。[vLLM 论坛 #1900](https://discuss.vllm.ai/t/native-fp8-wmma-support-for-amd-rdna4-rx-9070-xt-r9700-in-vllm/1900) 证实 gfx1201 有原生 FP8 WMMA（128 个 AI 加速器，Triton 自动编 WMMA），打开后 prefill 近翻倍、decode +25-63%。**FP8 路径是 RDNA4 的隐藏算力**——我们 `mma_s8 = trap` 只是 int8 指令不通，FP8 的 `v_wmma_f32_16x16x16_fp8` 是另一条指令（inline asm 或找编译器路径），值得专门验证。
  2. **tiling 与流水**：RDNA4 WMMA 是 16×16×16 小 tile，需要 64×64+ 的多指令并发 + 双发 + 深流水才逼近峰值；单 tile 流水浅是"35 TFLOPS"的典型成因。
  3. **flash attention**：我们 mixer-attn 197→1163ms/chunk（O(T²) 暴涨），@100k prefill 393s 里有相当一部分在 attention，不是 GEMM。社区 radiance/llama.cpp 都带 FA。GDN 走 recurrent 已 -46%，继续。
- **结论**：prefill 差距 = ①硬件算力没用上（35 vs 195/389）②attention O(T²) ③launch。修复顺序上 ①是最大杠杆（MLP 段 64 层 1072ms/chunk 若 35→150 TFLOPS，直接 -70%），但需要先证明官方 195/389 在本卡可达（microbench）。

---

## C. 架构级建议（基于数据，按物理账排序）

### C1. 只剩一条主线追 30 t/s：先修"带宽效率"（attention 满宽读 + GEMV）

**选它而不是投机、不是 KV 压缩的理由（物理账）**：

| 候选主线 | 单独收益（基于 11.8 t/s 现状） | 问题 |
|---|---|---|
| **带宽效率（attn+GEMV 修到 70-80%）** | 11.8 → **30-40 t/s**（attn 60→15ms 单独就 ~25；再修 GEMV 过 30） | 无副作用，是另外两条的前提 |
| KV int8/q8 压缩 | 上限 44.6→58.8（+31%），但不改效率 → 11.8 只到 ~15 | 需要 attn 内核能兑现减半的字节；当前 @97k NaN 未修 |
| MTP/投机 | 理论 ×2.5-3（11.8×3≈35 勉强过线） | 底数不稳则放大器受限制；MTP 本身有 bug；投机不减少每步物理读 |
| 继续调 GEMV TFLOPS | decode 无收益 | decode 每步 FLOP 极小（算力利用率 <2%），是带宽瓶颈不是算力瓶颈 |

**一句话**：KV 压缩是"把墙加高"（44.6→58.8），带宽效率是"从 26% 爬到 70%"；墙加高不爬坡没用，爬坡本身就够过 30 线。投机是爬完坡之后的涡轮。

### C2. 优先级排序（可执行清单）

| 优先级 | 动作 | 目标与依据 |
|---|---|---|
| **P0-1** | **decode attention 内核满带宽读 KV**：按 llama.cpp fattn-vec / flash-decode 思路重做 4kv head_dim 256 的访存布局（cache line 对齐、满宽读、消除 int8 K 反量化 4× 冗余） | attn 60ms→15ms，**单这一项 11.8→~25 t/s** |
| **P0-2** | **KV q8 正确性修复（@97k NaN 定位）+ 量化路径落地** | 上限 +31% 到 58.8；30 t/s 所需效率从 67% 降到 51%，余量翻倍 |
| **P1-1** | 三元 GEMV 对齐 llama.cpp mmvq：检查 ACO 冗余 wait / cache line 浪费（#21043 给的 17-20% 差距清单就是我们同款问题）、SIMT 解码内核继续优化 | GEMV 30-47% → 70%+，-10ms/步 |
| **P1-2** | launch 合并：recurrent GDN 已 -46%，把单内核化推广到全部 decode 路径（64 层×3 内核 launch 每步 ~5-10ms） | -5-10ms/步 |
| **P2-1** | **复核 GEMM 峰值探针口径 + fp16 WMMA microbench**（官方 195 是否可达）；若可达，prefill MLP 35→100+ TFLOPS | 这是 prefill 从 250→1000+ 的最大单点；顺带证明"跑满"说法 |
| **P2-2** | FP8 WMMA 路径探索（inline asm `v_wmma_f32_16x16x16_fp8`，389 硬件）——三元权重 0/±1 可无损映射 e4m3 | prefill 再翻倍（对标 radiance）；int8 死路但 fp8 是活路 |
| **P2-3** | prefill attention flash 化（mixer-attn O(T²) 197→1163ms/chunk 是 @100k prefill 大坑） | @100k prefill 393s 里 attn 是最大隐藏项 |
| **P3** | MTP 修复（v1.1 bug） | 底数 30 后 ×2.5-3 → 70-90 t/s；在这之前是浪费 |

**P0 组合的预期账**：attn 80%（6.55G→13.3ms）+ GEMV 80%（7.2G→14.6ms）+ launch 3ms ≈ **31ms/步 → 32 t/s（bf16 KV，不量化）**；叠加 KV q8 → ~47 t/s。**30 t/s 生死线在 P0 内即可达成，且不需要投机。**

### C3. 数据证明是死路（或已到边际）的方向

1. **LUT / 双组循环 / 8 行 CTA 类微优化**：SIMT 内核已吃到主要收益（15→24.5 t/s，[TARGETS.md](TARGETS.md)）；这些是 10-20% 级优化，在总带宽效率只有 26-48% 时，收益被"内核根本没把 DRAM 用满"掩盖——先修带宽，这类微优化才有兑现价值（且远小于 attn 60ms→15ms 的量级）。
2. **int8 WMMA（gfx1201 `mma_s8` trap）**：本机已确认 trap（[ARCH_REVIEW_BASELINE §四.1](ARCH_REVIEW_BASELINE.md)），int8 指令路径不通。但注意：**这只是 int8 指令不通，不是"低比特矩阵"都不通**——FP8 WMMA（389 TFLOPS 硬件）是另一条指令，社区已在 vLLM 上打通（[vLLM #1900](https://discuss.vllm.ai/t/native-fp8-wmma-support-for-amd-rdna4-rx-9070-xt-r9700-in-vllm/1900)），值得试 inline asm。
3. **用"提高三元 GEMM TFLOPS"追 decode**：decode 每步 FLOP ~0.4 GFLOP（64 层 × 1×d 维 GEMV），算力利用率 <2%，TFLOPS 翻 5 倍 decode 纹丝不动。decode 只吃带宽。TFLOPS 路线只对 prefill 有意义。
4. **int8 decode 当前路径**：实测比 bf16 更慢（7.5-11.8 vs 11.8-21.4，[ARCH_REVIEW_BASELINE §二](ARCH_REVIEW_BASELINE.md)）+ @97k NaN——int8 K 反量化冗余 4× 使量化白做。**在消除反量化冗余前，int8 decode 是负收益方向**，不是死路但要先修机制。
5. **追平 radiance 的"80-200 t/s 峰值"作为目标**：物理上单卡 no-MTP 底数就是 30-33（HN 社区共识 + UP 自述），峰值口径不可作为工程目标；目标应定为"底数 30 + MTP 放大"。

---

## D. 附：社区踩坑情报（与本项目直接相关）

- **Vulkan 是 27B 的坑，HIP 才是正路**：llama.cpp [#26663](https://github.com/ggml-org/llama.cpp/issues/26663) 确认 hidden_size ≥ 4096（27B 档）在 gfx1201 Vulkan 上 decode 塌到 ~100 GB/s 有效带宽（比 HIP 慢 5-7×）；Bonsai 三元 PQ2_0 在 Vulkan 甚至落 CPU（~2 t/s，[atomic.chat 指南](https://atomic.chat/blog/guides/how-to-run-bonsai-2-locally)）。我们引擎是 HIP 内核，方向正确。
- **hybrid GDN 长上下文是社区雷区**：llama.cpp [#27623](https://github.com/ggml-org/llama.cpp/issues/27623)——Qwen3.8-27B（hybrid Gated DeltaNet）decode @>80K 塌 25×（1.4 t/s）而 prefill 正常。我们是 16 full-attn + 48 GDN 的同类混合架构，@100k 是我们的主战场，**必须验证 GDN 层在长上下文的数值/性能退化风险**（llama.cpp 在 Bonsai 上 @100k 有 49.4 说明不是必然，但值得专门盯）。
- **R9700 decode 双峰**（33 vs 26 t/s，进程启动随机，[legacy-rocm-build#6347](https://github.com/ROCm/legacy-rocm-build/issues/6347)）：如果我们也看到同配置两次启动速度不同，这是已知社区现象，不是我们的回归。
- **ASPM 修复是带宽效率的免费午餐**：#21043 里 dense 模型从 56% 提到 79-83% 带宽利用率靠的就是 ASPM（电源管理）修复——**先查我们平台的 PCIe ASPM/电源状态是否吃掉带宽**，可能白拿 20%+。

---

## 来源清单

**本地（必读锚点）**：`TARGETS.md`、`ARCH_REVIEW_BASELINE.md`、`R9700-两视频-调研汇总.md`（同目录）。

**外部（全部结论出处）**：
- [llama.cpp RDNA4 实验讨论 #21043（带宽利用率 79-83%、15.58 GB/token、ASPM 修复、ACO 冗余）](https://github.com/ggml-org/llama.cpp/discussions/21043)
- [HN：单 R9700 Qwen3.8-27B q4_k_xl 无 MTP 最大 33 t/s；4×R9700 TP+MTP 80 t/s](https://news.ycombinator.com/item?id=49596054)
- [Alex K. Miller：Q8_0 590/19.2 → gfx1201+tp 1458/29.7 → radiance MXFP4 3948/184.9](https://alexkmiller.com/blog/2026/09/07/dual-r9700-llama-cpp-and-vllm.html)
- [AMD 官方 RX 9070 XT 规格（FP16 Matrix 195 / FP8 Matrix 389 TFLOPS）](https://www.amd.com/en/products/graphics/desktops/radeon/9000-series/amd-radeon-rx-9070xt.html)
- [vLLM 论坛：gfx1201 原生 FP8 WMMA（decode +25-63%、prefill 近翻倍）](https://discuss.vllm.ai/t/native-fp8-wmma-support-for-amd-rdna4-rx-9070-xt-r9700-in-vllm/1900)
- [llama.cpp #26663：Vulkan hidden≥4096 带宽塌陷 5-7×（用 HIP）](https://github.com/ggml-org/llama.cpp/issues/26663)
- [llama.cpp #27623：Qwen3.8-27B hybrid GDN decode @>80K 塌 25×](https://github.com/ggml-org/llama.cpp/issues/27623)
- [Puget：R9700×2 vLLM FP8 TP2 156.2 tok/s、+MTP 320.2（聚合）](https://www.pugetsystems.com/labs/articles/amd-radeon-ai-pro-r9700-dual-gpu-ai-inference-performance)
- [atomic.chat：Bonsai-2-27B 部署指南（Vulkan 落 CPU、HIP 正路）](https://atomic.chat/blog/guides/how-to-run-bonsai-2-locally)
- [legacy-rocm-build#6347：R9700 decode 双峰 33 vs 26 t/s](https://github.com/ROCm/legacy-rocm-build/issues/6347)
