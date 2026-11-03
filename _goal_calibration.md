# NInfer→HIP (gfx1201) 目标校准（2026-09-29，来自项目记忆 + 视频基准换算）

**视频基准**（用户提供的视频，NInfer 原版 + N 卡）：单流均值 179 / 峰值 370 t/s（含 MTP），并发均值 948。
视频作者 = `shensanshu/ambolio-base`（上游 NInfer 项目）作者本人。

**换算到本机 RX 9070 XT（644 GB/s）**——视频那张卡大概率是 RTX 5090（1792 GB/s），带宽比 2.78×：

| 目标 | 5090（视频） | 折算到 9070 XT |
|---|---|---|
| 均值 179 t/s | 1792 GB/s | ~64 t/s |
| 峰值 370 t/s | — | ~133 t/s（靠 MTP 命中高峰） |

**单流 roofline**：27B PQ2_0 ≈ 6.4 GB 权重 / 644 GB/s → **上限 ~92-100 t/s**。

- 我们现在：decode 42-45 t/s = **46% roofline**
- 原版在 4080S（736 GB/s）上 62-64 t/s = **68% roofline**
- llama.cpp PQ2_0 = 41.1 t/s / **+drafter 75.7 t/s**（4080S）

**所以分两步：**

1. **先把 decode 内核效率压到 60-65**（68% roofline，纯优化可达——旧 HANDOFF 行 605 当时就算出 26.4 → 目标 50-60）。
2. **再靠 MTP 把"看到的速度"推过 100**（tokens/round 3.12 已达标，与上游官方 3.17 一致）。

第 ② 步的瓶颈 = 单轮 101 ms 里 verify(T=4) 占 72 ms；T=4 前向 57 ms = mlp 25.4 + gdn 17.5 + attn 11.6，其中 gdn 是按 token 串行的物理必然（kChunkSize=64，T=4 永远走 tail），mlp/attn 有 ~19 ms 浪费可救。

**MTP 结论修正（重要）**：MTP 没有坏 —— draft=3 实测 3.12 tokens/round，与上游官方 `docs/performance/qwen3.8-27b.md` 的 3.17 一致。之前"AR 步骤有 bug"的判断是错的，无视之。teacher-forcing / position-shift / Direct-Masked 三组实验的"没变化"正是因为本来就没错。

**DFlash2**（tokens/round 4.5-6.7，上游 decode 84-267 tok/s）被 `linear_topk` 挡住：`src/ops/linear_topk/linear_topk.cpp:38` 只认 Q8/FP8/Q4 头；上游同样没有 PQ2_0 分支（上游 DFlash2 用单独的 companion 权重）。要解锁就得给 linear_topk 写 PQ2_0 分支（复用现有 `gemv_smem n=248320 k=5120` 的 318 MB lm_head 内核 + top-16 归约）。
