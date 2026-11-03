# 交接文档 B30：『代码 vs 模型』判定 + 待跑对照实验（2026-10-11）

> **本会话结论**：**投机 0-15% 接受率是代码问题，不是模型问题**。同一 Bonsai v3 模型文件，官方 N 卡引擎实测 MTP 70.4% 接受率 / 1.83-2.15x 正收益；我们在 gfx1201 + int8 内核上只有 0-15%。权重完全一样 → 差距只能来自 AMD 移植代码。当前最可疑分岔 = **int8 KV 缓存路径**（B28/B29 全在 `--kv int8` 下测）。下一步关键实验：`--kv bf16` 重跑 MTP，看接受率是否回升。
> ⚠️ **GPU 占用中**：本次只归档，未跑任何验证。跑测等用户空闲信号。

## 一、核心判定（证据闭环）

| # | 证据 | 来源 | 结论 |
|---|---|---|---|
| 1 | Bonsai v3 的 MTP head = "Qwen3.8-27B's head **fine-tuned on frozen Bonsai 2 features**" | WaveCut Bonsai README (S 盘) | 模型头是真实训练、对齐 Bonsai 的 |
| 2 | 官方引擎跑**同一文件**：MTP 3 drafts = 172-329 tok/s（1.83-1.92x），`--lm-head-draft` 接受率 **70.4%** | 同上 README + `docs/performance/qwen3.8-27b.md` | 官方同一模型投机健康 |
| 3 | 我们在 gfx1201：MTP 接受率 ~15%、DFlash2 0%、`--lm-head-draft` 0% | B28/B29 实测 | 代码路径有问题 |
| 4 | 3.12 tokens/round（≈78% 接受率）是 **D 盘 9.81 模型 + bf16 旧内核**的旧数据（用户确认） | 用户 + HANDOFF | 不适用于当前 E 盘 9.56 + int8 → 不构成"MTP 本来就健康"的证据 |

**结论**：权重同、官方 70% vs 我们 0-15% → **差距 100% 在移植代码，不是模型头/CUDA 侧差异**。

## 二、已排除的分岔点（逐行对照官方 iamwavecut-ninfer-all）

| 位置 | 官方 | AMD 移植 | 判定 |
|---|---|---|---|
| `mtp_bridge_and_propose` | 同 | 同（+debug 计时） | ✅ 一致 |
| `mtp_decode_batch_body` AR 链 | 同 | 同（+NINFER_MTP_TEACHER 诊断） | ✅ 一致（token 链、hidden 回喂、slice 维度全同） |
| `mtp_forward_core` / stem / tail | `embed_tokens(signs)`、`text_qk_norm_rope`（融合）、`causal_softmax_attention(&gate)`、`window_mtp_attention` | `ops::embedding`、`rmsnorm+text_rope`（拆开）、外层 `sigmoid_mul`、**无窗口化**、AR 步强制空 valid | ⚠️ 见下 |
| `mtp_forward_decode_batch` | 同 | **逐行相同** | ✅ 一致 |
| `load/mtp.cpp` | 18 行 | 18 行**完全相同** | ✅ 一致 |

**逐项判定**：
- `ops::embedding` vs `embed_tokens(signs)`：AMD 主模型 decode 同样用 `ops::embedding`（且 load.cpp 已完整加载 hadamard_signs）→ **主模型正确证明非分岔**。
- `text_rope` 拆开 vs `text_qk_norm_rope`：官方注释明确 yarn 激活时两者**逐位相同**。
- 外层 `sigmoid_mul` vs gate 融合：官方注释明确 **bit-identical**。
- `window_mtp_attention`：可选项，默认 `mtp_attention_window=0` 关闭 → **非主因**。
- **AR 步 width==1 强制空 valid**（`NINFER_MTP_MASKED` 可恢复原路由）：AMD 为了让 AR 步走已验证的 T1 WMMA 路径。**这是唯一未被洗清的 MTP 独有改动**，但主模型 decode（同样 T1+int8）是正确的 → 需要 bf16 KV 对照才能定性。

## 三、最可疑分岔：int8 KV 缓存路径

**关键事实**：B28/B29 所有投机测试都在 `--kv int8` 下跑（基线 28.4 t/s 也是 int8）。MTP/DFlash2 的 draft 与 verify 都依赖 KV cache 的写入与读取，而 AMD 的 int8 KV 路径（`causal_decode_t1_wmma` KInt8 分支 + staging）与官方 CUDA 路径差异最大。

**决定性实验（GPU 空闲后跑）**：
```
# 同一模型、同一 ids、同一 draft 窗口，只切 KV 存储：
ninfer_mini_nordc.exe E:\ninfer-models\Ternary-Bonsai-2-27B-ninfer-v3.ninfer x \
  --ctx 512 --ids <cap 用> --max-new 64 --kv int8 --spec mtp --draft-tokens 4 --no-graph
ninfer_mini_nordc.exe E:\ninfer-models\Ternary-Bonsai-2-27B-ninfer-v3.ninfer x \
  --ctx 512 --ids <cap 用> --max-new 64 --kv bf16 --spec mtp --draft-tokens 4 --no-graph
```
- **若 bf16 接受率回升**（如 >40%）→ int8 KV 路径是分岔点，修 `decode_t1_wmma` KInt8 / `small_t_i8` 的 MTP 相关语义。
- **若 bf16 仍 0-15%** → 分岔在 hidden 状态流逻辑（AR 步 hidden 传递），继续对拍 AR 步的 hidden 数值。

**补充对照**：`--kv bf16` + `--spec dflash2 --draft-tokens 4`，DFlash2 独立 5 层草稿若也回升 → 进一步坐实 int8 KV 路径。

## 四、其他待办（GPU 无关）

1. **源码差异归档**：`text.cpp` mtp_forward_tail 的 AR 空 valid、无窗口化，已在本次逐行对照确认与官方唯一实质差异（窗口化可选项不算）。
2. **发布前清理**（沿用 B29 §四）：`NINFER_ACCEPT_SINGLE` / `NINFER_ACCEPT_FORCE_SINGLE` 合并默认；sources.cmake 补 q4 shapes×4 + linear_topk/ternary.cu + dynamic_grouped_conv/q4/*；README 性能表如实写（基线 28.4 + 投机 10.7-24）。
3. **GitHub 发布等用户显式确认**。

## 五、基线（不变）
- int8 @32k graph 27.7-28.4 t/s（cap75/55 逐字正确）；no-graph 23.3；本机普通 decode no-graph 34-37 t/s（ctx 512 小）
- exe：`build/ninfer_mini_nordc.exe`（2026-10-11 09:41）
- 模型：`E:\ninfer-models\Ternary-Bonsai-2-27B-ninfer-v3.ninfer`
- 输入：`probe_rebuilt/ids_N.txt`（52/60/80/100），cap 用 ids_N + 逐字比对

> 纪律：改前备份；只看墙钟 + QPC；cap 用 ctx 512；发布等用户确认。