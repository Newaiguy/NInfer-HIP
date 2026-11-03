# 🚀 交接文档 B29：DFlash2 全链路跑通 + 投机最终结论（2026-10-11）

> **本会话结论**：DFlash2 已**全链路跑通**（q4 shape 补齐 + ternary topk + q4 conv + bf16 shared 修复），cap 逐字正确，**但接受率 0、每轮 0.09s 只产 1 token，无正收益（10.7 t/s < 基线 28.4）**。结合 MTP（接受率 ~15%，22-24 t/s），**本模型投机组件与主模型预测系统性不一致，两个投机后端均无正收益**。普通 decode 回归正常（34-37 t/s，未破坏）。上一份：`HANDOFF_B28_MTP_DFLASH2_FINDINGS.md`。

## 一、DFlash2 全链路修复记录（今日新增）

DFlash2 冒烟从 `q4 linear: unsupported shape` 一路修到跑通，共 5 层问题：

1. **q4 shape 缺 4 个**（5120×4096 / 5120×17408 / 5120×25600 / 256×5120）：
   - `q4_shapes.h` + `q4_dispatch.cpp` 注册；新建 `shapes/n5120_k4096.cu`、`n5120_k17408.cu`、`n5120_k25600.cu`、`n256_k5120.cu`
   - 大 K（17408/25600）的静态 GEMV schedule 超 `kGroupsPerWarpTile≤32` → **tokens==1 改用 `launch_q4_gemv_r4_w1_direct`（动态 K）**，tokens>1 走 ksplit/mma
2. **linear_topk 缺 T2 ternary 支持**（DFlash2 selector 用 proposal/out head，qtype=11）：
   - `linear_topk.cpp` 加 `T2Full` profile（`resolve_profile` + execute + 两个重载放行）
   - 新建 `linear_topk/ternary.cu`：**ternary_dispatch 全算 logits + 每列单 block top-16 归并**（`linear_topk_ternary_launch` / `linear_topk_ternary_reduce_launch`，支持 id_map 翻译 indexed 域）
3. **dynamic_grouped_conv add 缺 Q4 支持**（Bonsai 的 branch projection 是 Q4_G64，上游假设 Q8）：
   - 新建 `dynamic_grouped_conv/q4/q4_dynamic_grouped_conv_add_materialized.cu`：**q4 GEMV 物化 BF16（复用已补 shape）+ 复用 Q8 的 finish_kernel（卷积+residual）**
   - wrapper `require_finish_projection_weight` 接受 Q4/Q8；`linear_dynamic_grouped_conv_add` 按 qtype 分派
   - `require_finish_nonoverlap` 的 code/scale bytes 按 Q4（每字节 2 code）修正
4. **bf16 n256_k5120 shared 超限**：`Bf16N256K5120MmaSchedule<16,8>` 需 96KB 动态 shared，**gfx1201 sharedPerBlock=64KB**（实测）→ `<8,8>`（48KB）
   - `n256_k5120.cu` 的 select 改 `tokens<=76 ? <8,8> : <8,16>`
5. **sparse accept 也撞 AMD multiblock bug**（DFlash2 走 `speculative_accept_sparse_drafts`，proposal_q 非空）：
   - `target_verification.cpp`：`NINFER_ACCEPT_SINGLE=1` 时 sparse 也走 **raw_greedy warp accept**（绕开 partial/group multiblock）
   - 补 `ScopedTernaryVerifyMode` RAII（ternary_dispatch.h，之前缺定义导致 MSVC 编译失败）

## 二、投机最终结论（MTP + DFlash2 都无正收益）

| 后端 | 接受率 | 每轮耗时 | net decode | vs 基线 28.4 |
|---|---|---|---|---|
| 无投机（基线） | - | 0.035s/token | 28.4 t/s（graph）| - |
| MTP (k=1) | ~15% | ~0.05s | 22-24 t/s | 慢 |
| MTP (k=4) | ~0-15% | 更大 | 13 t/s (teacher) | 慢 |
| DFlash2 (k=4) | **0**（extent=4 全拒）| **0.09s/轮只产 1 token** | 10.7-11.2 t/s | 慢 2.6x |

**关键证据**：
- DFlash2 `[dflash-per-round] count=1 accepted=0 extent=4 seconds=0.090`（每轮 4 个草稿全拒）
- MTP `--lm-head-draft`（用主模型自己的 lm head 当草稿）也 0 接受率 → **draft 与 verify 的 hidden 状态流系统性不一致**，不是简单"模型头预测差"
- 链路全部正确（cap 逐字对、position/verify/accept 判定对），**是模型组件/状态流问题**

**结论**：投机在"Ternary-Bonsai-2-27B-ninfer-v3"模型上是负收益。发布 GitHub 时如实写：**投机后端已移植跑通但接受率 0-15%，实测无加速，保留实现供参考/后续研究**。

## 三、源码改动清单（相对 B28）

| 文件 | 改动 |
|---|---|
| `ops/linear/q4/q4_shapes.h` `q4_dispatch.cpp` | +4 shape（4096/17408/25600/256×5120）+ `[q4-shape]` 诊断 |
| `ops/linear/q4/shapes/n5120_k4096.cu` `n5120_k17408.cu` `n5120_k25600.cu` `n256_k5120.cu` | 新建（大 K 用 r4_w1_direct GEMV）|
| `ops/linear_topk/linear_topk.cpp` | +T2Full profile + execute/重载放行 |
| `ops/linear_topk/ternary.cu` | 新建：ternary 全 logits + 单 block top-16 |
| `ops/linear_topk/linear_topk_launch.h` | +ternary launch 声明 |
| `ops/dynamic_grouped_conv/q4/*` | 新建：Q4 物化 + finish 复用 |
| `ops/wrapper/dynamic_grouped_conv.cpp` | Q4 分派 + Q4 plane 大小 |
| `ops/linear/bf16/shapes/n256_k5120.cu` | `<16,8>`→`<8,8>`（64KB shared 上限）|
| `models/qwen3_5/program/speculative/target_verification.cpp` | sparse 强制 raw_greedy（NINFER_ACCEPT_SINGLE）|
| `ops/linear/ternary/ternary_dispatch.h` | +ScopedTernaryVerifyMode RAII |
| `models/qwen3_5/program/decode.cpp` | +`[dflash-per-round]` 诊断（NINFER_DFLASH_DIAG）|

**重要**：DFlash2 跑通需要 `NINFER_ACCEPT_SINGLE=1`（sparse+multiblock 在 gfx1201 坏的绕过）。**compile_one.py 已默认 `-DNINFER_ACCEPT_FORCE_SINGLE`**（MTP greedy 版放行）。发布前应把这两个合并成默认行为（见下）。

## 四、发布 GitHub 前的清理清单

1. **统一投机绕过**：把 `NINFER_ACCEPT_SINGLE=1`（greedy launcher + sparse raw_greedy）做成默认（去掉 env 开关，直接走 single/raw_greedy），或至少在 README 写明投机需该 env
2. **清理诊断**：`[q4-shape]`、`[ltk-profile]`、`[conv-finish]`、`[dflash-diag]`、`[dflash-per-round]` 建议保留（诊断有用且 env 门控）或删
3. **sources.cmake 补全**：新文件（q4 shapes×4、linear_topk/ternary.cu、dynamic_grouped_conv/q4/*）**未加进 sources.cmake**，全量 CMake 构建需补
4. **README 性能表**：基线 28.4 t/s（graph）+ 投机实测 10.7-24 t/s（如实写无加速）
5. **敏感信息**：ids 路径、代理、本地路径清理

## 五、基线（不变）
- int8 @32k graph 27.7-28.4 t/s（cap75/55 逐字正确）；no-graph 23.3；本机普通 decode no-graph 34-37 t/s（ctx 512 小）
- exe：`build/ninfer_mini_nordc.exe`；回滚：`backup_b265/infer_mini_nordc_night.exe`
- 模型：`E:\ninfer-models\Ternary-Bonsai-2-27B-ninfer-v3.ninfer`

> 纪律：改前备份；只看墙钟 + QPC；cap 用 ctx 512；发布等用户确认。
