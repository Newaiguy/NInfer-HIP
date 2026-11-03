# 交接文档 B31：MTP int8 vs bf16 对照实验（决定性测试结果，2026-10-11）

> **本会话结论**：B30 判定的最可疑分岔——**int8 KV 缓存路径——已被本对照实验排除**。`--kv bf16` 与 `--kv int8` 接受率几乎相同（8.7% vs 16.5%），bf16 甚至略低。**MTP 0-15% 接受率的分岔不在 KV 存储类型，而在 hidden 状态流逻辑**（MTP draft hidden 与 verify 路径 target hidden 系统性不一致）。

## 一、实验设计（B30 待跑实验 #1）

**目的**：区分 0-15% 接受率的分岔是 **int8 KV 缓存路径** 还是 **hidden 状态流逻辑**。

**方法**：同模型、同 ids、同 draft 窗口，只切 KV 存储（`--kv int8` vs `--kv bf16`）。若 bf16 接受率回升 → int8 KV 路径 bug；若不回升 → hidden 状态流逻辑。

## 二、实测数据

| KV 存储 | rounds | tokens 生成 | 接受率 | 备注 |
|---|---|---|---|---|
| int8 | 106 | 127 | **16.5%** | 与 B28 一致 |
| bf16 | 116 | 127 | **8.7%** | 略低 |

**命令**：
```
./build/ninfer_mini_nordc.exe E:/ninfer-models/Ternary-Bonsai-2-27B-ninfer-v3.ninfer x \
  --ctx 512 --ids probe_rebuilt/ids_52.txt --max-new 128 \
  --kv int8|bf16 --spec mtp --draft-tokens 4 --no-graph
```

**接受率统计方法**：grep `count=N accepted=M` 行，`accept_rate = Σaccepted / Σcount`。

## 三、结论与排除

1. **❌ 排除：int8 KV 缓存路径**——bf16 不回升，不是 KV 量化/反量化的 bug。
2. **✅ 指向：hidden 状态流逻辑**——draft 产生的 hidden 与 verify 的 target hidden 系统性不一致。

**旁证（B28/B29 已有）**：
- `--lm-head-draft`（draft 用主模型自己的 lm head 打分）也 0 接受率 → 同一模型同一位置却系统性不一致
- `NINFER_MTP_TEACHER=1`（喂 target 真实 token）接受率改善到 count=2 accepted=1 → AR 步本身正确，是 **draft 输入漂移**
- ar_hidden rms≈1.84 vs target_hidden rms≈1.46，不在同一数值空间

## 四、下一步候选（下个会话，按嫌疑排序）

1. **MTP draft0 的 hidden 来源 vs verify hidden 路径**：proposal_argmax 用的 hidden（ar_hidden/final_hidden）与 verify 在"同一位置"算出的 hidden 系统性不同。对比 `mtp_forward_decode_batch` 的 draft0 输入 hidden 与 `target_verify_batch` 的 target hidden 是否来自同一条路径。
2. **MTP 头权重加载/布局**：MTP head 是 Q8（ProCreations 的头），若 AMD q8 反量化/布局有偏差（尽管主模型 t2 正常），会 ar_hidden 值域正常但数值错位。可对拍 N 卡参考。
3. **逐层 dump 对拍**：dump MTP forward 每层 hidden vs 官方/参考实现，首分叉层 = 病灶。

## 五、相关资产（下个会话继续时用）

- 引擎：`build/ninfer_mini_nordc.exe`
- 模型：`E:\ninfer-models\Ternary-Bonsai-2-27B-ninfer-v3.ninfer`
- 输入：`probe_rebuilt/ids_52.txt`（或 ids_60/80/100）
- 诊断开关：`NINFER_MTP_DEBUG=1`（dump 中间量）、`NINFER_MTP_TEACHER=1`（teacher forcing）、`NINFER_MTP_MASKED=1`（AR 步走 masked 路由）

> 纪律：改前备份；只看墙钟 + QPC；cap 用 ctx 512；发布等用户确认。