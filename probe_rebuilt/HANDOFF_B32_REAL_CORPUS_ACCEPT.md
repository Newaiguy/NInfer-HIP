# 交接文档 B32：真实语料 MTP 接受率对照（想法 1 证伪 + hidden bug 确认，2026-10-11）

> **本会话结论**：用户假设"16.5% 接受率可能是自由文本正常值（lucebox prose 17.0%），换代码语料应升到 40-50%"——**被硬数据证伪**。真实代码 7.4%、真实 prose 1.1%，**比退化输入 ids_52 的 13.4% 更低**。16.5% 不是语料效应，MTP 的 draft/verify 系统性不一致是**真实且与语料无关的 bug**，方向锁定在 hidden 状态流。

## 一、完整实测数据（同一引擎、同一参数：ctx + spec mtp + draft-tokens 4 + kv int8 + no-graph + NINFER_ACCEPT_SINGLE=1）

| 输入 | 类型 | rounds | tokens | accept 率 |
|---|---|---|---|---|
| ids_52（token 271×52） | 退化重复 token | 110 | 127 | 13.4% |
| 真实代码（fib/quicksort/binary_search，385 tok） | 代码 | 88 | 95 | **7.4%** |
| 真实 prose（AI 史，94 tok） | 自由文本 | 94 | 95 | **1.1%** |

**B31 的 16.5%** 是在**未带 NINFER_ACCEPT_SINGLE** 下跑 ids_52 得的（multiblock 崩与否不影响 accept 计算，但口径不一致）。带 env 后 ids_52 = 13.4%。

## 二、关键发现

1. **❌ 证伪：16.5% 是语料效应** —— 真实文本更低（代码 7.4% / prose 1.1%），不是"自由文本正常值 17%"。
2. **✅ 确认：hidden 状态流 bug 真实存在，与语料无关** —— 真实 prose 下 draft 几乎全错（1.1%），只有退化重复 token 能靠概率蒙对。
3. **⚠️ 执行层关键**：真实文本 prompt（>单行）触发 **multiblock group-finalize 崩溃**（`MTP batch returned invalid row metadata`, count=0）→ **必须 `NINFER_ACCEPT_SINGLE=1` 才能跑真实文本**。这解释了为什么之前只能用 ids_N 测（单行不触发 multiblock）——**之前的 MTP 测试全在退化输入上做的**。
4. **为什么 prose 1.1% 极低**：我们的 MTP 是**共享 lm_head**（draft hidden 过同一个 lm head 打分），draft hidden 与 target hidden 系统性错位 → 提案偏向错 token。这正符合"hidden 流 bug"（B31 已锁定），与用户想法 2（独立 drafter 不需 hidden 对齐）不矛盾——**共享 lm_head 的 MTP 恰恰需要 hidden 对齐**。

## 三、下一步（按成本排序，下个会话）

1. **--lm-head-draft 0% 路径 dump**（用户想法 3）：逐层对比 AR/verify 同一位置 hidden，首分叉层 = 病灶。这是最有力的定位。
2. **MTP draft0 输入 hidden 取行核对**：draft0 的 hidden 到底是哪一行（ar_hidden 第几行 vs 该位置真实 hidden）。
3. **MTP 头 Q8 布局对拍**（用户想法 4）：第二嫌疑，bf16 没回升所以降级。
4. **draft-tokens 8/12 或窗口调参**（用户想法 5）：救性能用，但先确认 hidden bug。

## 四、测试资产

- 引擎：`build/ninfer_mini_nordc.exe`（需 `NINFER_ACCEPT_SINGLE=1` 跑真实文本 MTP）
- 模型：`E:\ninfer-models\Ternary-Bonsai-2-27B-ninfer-v3.ninfer`
- 代码 prompt：`/tmp/code_prompt.txt`（本会话生成）
- prose prompt：`/tmp/prose_prompt.txt`（本会话生成）
- 退化 ids：`probe_rebuilt/ids_52.txt`（token 271×52，注意是退化输入非 prose）

> 纪律：改前备份；只看墙钟 + QPC；cap 用 ctx 512；发布等用户确认。