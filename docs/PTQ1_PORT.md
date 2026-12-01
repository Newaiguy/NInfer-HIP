# PTQ1 原生移植设计（0.2.0）

> **状态（2026-12-01）：搁置，0.2.0 作废。** 本文原计划作为 0.2.0 的主线；
> 实测 PTQ1_0 的瓶颈是 base-3 提取的 ALU 指令数（8K decode 24.7 t/s，PQ2 同族 36.1，
> GSQ GGUF 35.0），收益不足以支撑一次大版本，版本线回到 0.1.6。本文仅作存档与
> 条件化结论记录，不再作为路线图。


## 0. 先说清楚：为什么不做「转码成 PQ2」

转码能让 PTQ1 立刻跑起来，但它是绕过闸门、不是移植：

- 体积：每组 28 B → 34 B（32 B 码 + 2 B scale），权重 5.93 GB → 约 7.19 GB，**+21%**
- 三值模型的价值恰恰是「权重少 ⇒ 每步读得少 ⇒ 快」。转码把这部分价值原样吐回去
- 之后想再要速度，还得回来重写内核 —— 等于改两次

视频里那台机器上的稠密 27B 跑出 MoE 速度，靠的就是 1.5–2 bit 权重 + 配套内核。所以 PTQ1 要作为**一等格式**拥有自己的 GEMV / MMA 路径。

## 1. 现状与差距

数据通路：

```
artifact (28 B/组, [qs24|qh2|d2] 交错)
  → materializer 加载期重排成三平面 (codes | high | scales)
  → PTQ1RowSplitStorage (group 128, base 24, high 2, scale 2)
  → PTQ1SimtDecodeAtom（通用 SIMT 解码）
```

闸门（`ninfer/src/ops/linear/ternary/ternary_rowsplit_gemm.cu`）：

```cpp
// :233 gemv_admits / :463 mma_admits
return (w.qtype == QType::PQ2_0_G128 || w.qtype == QType::T2_G128_FP16) &&
       w.qhigh == nullptr && ...;
```

PTQ1 有 high 平面、并且不在白名单里 ⇒ decode 拿不到 GEMV，prefill 拿不到 WMMA。

实测（8K 任务，`build/infer_mini_ptq.exe`）：

| 模型 | 权重 | prefill | decode |
|---|---|---|---|
| PQ2 2.5 | 7.19 GB | 487.8 | 36.6 |
| PTQ1 2.5 | 5.93 GB | 20.0 | 8.5 |

带宽算术：5.93 GB ÷ 500 GB/s ≈ 11.9 ms/步 ⇒ **单流上限约 84 t/s**（IQ3_S 是 42.5）。所以 PTQ1 的潜力不是「追平 PQ2」，而是「接近两倍」。

## 2. 目标（写进 0.2.0 验收）

| 指标 | 目标 | 依据 |
|---|---|---|
| decode @8K | ≥ 55 t/s | 上限 84 的 65%，与 IQ3_S 同比例 |
| decode @128K（无窗口） | ≥ 30 t/s | 受 attention 限制，与 IQ3_S 的 27.8 同档 |
| prefill @8K | ≥ 450 t/s | 与 PQ2 同档（compute-bound） |
| 数值 | 与现有 SIMT 路径逐位一致 | 移植不得改变解码公式 |

## 3. 内核设计

### 3.1 decode GEMV（T = 1）

复用 PQ2 的 shared-activation GEMV 骨架（32 行/CTA、激活进 smem、每行一个 warp 段），只换权重解码：

- 每 128 权重一组，读 28 B：`qs[0..24)` 五进制 5 码/字节（16/16/8 三段）+ `qh[0..2)` 2 位/字节
- 解码 `q = raw * POW3[trit]; xi = (q * 3) >> 8; value = (xi - 1) * scale`，`POW3` 用编译期常量表
- 段边界（80 / 120）是固定常量，warp 内三个分支但都只落在固定 lane 上，不发生发散

预期：与 PQ2 GEMV 同 ILP，权重流量少 18% ⇒ 应比 PQ2 的 36.6 更快。

### 3.2 prefill MMA（T ≥ 2）

PTQ1 是 5-trit 打包，不能像 PQ2 那样直接进 WMMA 的 2-bit fragment。两条路：

- **A. CTA 内 staging（首选）**：每 CTA 把 `128K × 32` 行的 PTQ1 块解成 bf16 写 smem（32 KB，与现有 smem-fragment 版同尺寸），再走 `wmma`。多一次 smem 写，但 prefill 是 compute-bound，且权重读得少 18%
- **B. 软件 MMA**：`ldmatrix` + 手写 fragment，完全避开 staging，但代码量约为 A 的 3 倍

先做 A，用现有 `NINFER_PREFILL_WMMA1` 开关做 A/B，不达标再上 B。

### 3.3 不需要动的地方

- `attn_input_proj` / `gdn_input_proj` 的 row-view 已按父对象切分，格式无关
- `linear_add` / `linear_swiglu` 经 `launch_by_qtype` 分派，加 case 即可
- 加载期重排（`materializer.cpp` 的 PTQ1 分支）保持现状，三平面布局不变

## 4. 需要的闸门修改

```cpp
// gemv_admits: 允许 PTQ1（high 平面 2 B 是格式固有，不再是排除条件）
const bool ternary = w.qtype == PQ2 || w.qtype == T2 || w.qtype == PTQ1;
const bool qhigh_ok = (w.qtype == PTQ1) ? true : (w.qhigh == nullptr);
return ternary && qhigh_ok && w.padded_shape[1] == w.k && ...
```

`mma_admits` 同理，但只对 staging 版放行。

## 5. 里程碑

| 阶段 | 内容 | 验收 |
|---|---|---|
| M1 | PTQ1 参考解码器（host）+ 单测：128 值一组，对比 device dump | 逐字节一致 |
| M2 | decode GEMV | 8K ≥ 50 t/s，输出 token 与 SIMT 版逐位一致 |
| M3 | prefill staging WMMA | 8K prefill ≥ 450 t/s |
| M4 | MTP × PTQ1 | 需先支持 MTP 头的 `gguf_q4_0`（另开） |
| M5 | 0.2.0 打包 | 门禁 + 九图 + 速度矩阵 + 文档 |

## 6. 风险

- **5-trit 解码的分支均衡**：80/120 分段在 warp 内固定，但每个 lane 的字节取法不同，需实测指令数
- **staging 可能拖慢 prefill**：先 A/B，不达标转 B
- **数值漂移**：`(q*3)>>8` 的截断必须与 `PTQ1SimtDecodeAtom` 完全一致，M1 就是为这条设的
- **MTP 头**：`gguf_q4_0` 目前 loader 不认，PTQ1 想开 MTP 必须先补这个格式

## 7. 与视频口径对齐

视频里的卖点是「稠密 27B 跑出 MoE 速度」，基础是低比特权重 + 专门内核。我们的对标：

- 同卡同任务，PTQ1 应显著快于 IQ3_S（42.5 上限 → 84 上限）
- 验收数字进 `docs/VIDEO_DATA.md` 的三档配置表，而不是只写实验室数据
- 对外只说能复现的数：8K decode、128K 窗口 decode、prefill 三项
