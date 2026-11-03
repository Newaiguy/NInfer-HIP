# B36 — MTP 修复后的实测全景（2026-10-29 晚）

## 1. 已修复并生效
`decode_t1_simt.cuh` 两个软最大化 bug（详见 HANDOFF_B35_MTP_SIMT_FIX.md）。修复后 MTP 注意力 `||a||` 由恒 0 变为 0.19。

## 2. 12K 上下文：MTP 已经赢了（tasks_ascii.txt, prompt=12427, ctx16384, int4 rk4v4-e8, max-new 24）
| 配置 | decode t/s | 每轮接受率 |
|---|---|---|
| AR (graph on) | 30.82 / 30.97 | — |
| MTP dw1 no-graph | 32.84 / 37.44 / 30.13 | 0.533 / 0.769 / 0.438 |
| MTP dw1 graph on | 31.88 / 36.02 | — |
| MTP dw2 graph on | 25.39 | — |
| MTP dw3 graph on | 26.74 | — |
⇒ **dw1 是唯一划算的档位**，平均 1.5 token/轮，decode 最高 37.4（≈ kvmem 32K 的 37.04）。
⇒ dw2/dw3 反而更慢：draft 链自回归退化（`drafts 20 20 20`、`63 42181 63`），第 2 张草稿命中率极低。

## 3. 32K/45K 上下文：MTP 输出变成纯数字垃圾（新的严重 bug）
- 语料 `tasks_ascii32k.txt`（82K 字符，实测 **prompt=45102 token**），ctx65536：
  - AR：`760 1156 6587 728 310 4087 494 279 3766 1414 13 ...`（正常英文），prefill 512.0 decode **24.20**
  - MTP dw1 no-graph：`104952 6115 97149 97237 103853 96280 3709 110931 ...`（**纯 token-id 垃圾**），prefill 518.6 decode **18.50**，接受率 0.211
- 判据：同一次运行里 AR 正常、MTP 垃圾 ⇒ 问题在 MTP 的 verify/window 路径，不是 KV append、不是 prefill。
- 下一步：把语料从 45102 往下切（32K / 24K / 16K）二分出阈值；重点怀疑 `causal_decode_t1_simt_multi_token_launch` 的 split 覆盖（`[simt-splits] engine_splits=32`）在长上下文下只覆盖部分窗口，或多 token kernel 的窗口 clamp 与 AR 不一致。

## 4. 新发现：引擎输出不确定（每个 run 不同），已排除的假设
- 同一命令重复运行，首 token 与后续 token 都不同（`_d_ar1`=`40 1044 12910...` vs `_d_ar2`=`2064 5686 1040...`）。
- 已排除：
  - **不是 graph**：`--no-graph` 三次也不同（`40 1044 14169` / `40 1436 488` / `2064 5686`）。
  - **不是 batch/采样器 tie**：logit-probe 打的是采样前 raw logits，ref5125 从 -0.9 到 12.8 差 13+，是真数值差。
  - **不是 inter-kernel 竞态**：`AMD_SERIALIZE_KERNEL=3`（所有内核串行）+ `--no-graph` 仍然不同（`1919 3134 318 429` vs `1919 3296 318 429`），步进 logits 13.9375/3134 vs 13.375/3296。
  - **不是 state 未清零**：`StateImageStore::reserve_reset`（`storage/state_store.h:152-164`）与 `activate_reset`（`:166-175`）都会 `device_->zero_slot`；主路径走 `transactions/materialization.cpp:699 + :710`。
- 结论：**intra-kernel（内核内）不确定性**——可疑点是最小内核里的 warp 归约/未初始化 shared，或 `padded` 列参与 reduction。修复判断不能靠单次 A/B，必须重复 3 次取中位数。

## 5. 复现命令
- 12K：`python probe_rebuilt/run_capture.py build/ninfer_mini_nordc.exe E:/ninfer-models/Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer --tasks tasks_ascii.txt --ctx 16384 --max-new 24 --kv rk4v4-e8 --spec mtp --draft-tokens 1`
- 每轮接受率必须 `--no-graph` + `NINFER_MTP_DEBUG=1`（graph 下会 `hipErrorStreamCaptureUnsupported` 崩）。
- logit-probe 也必须 `--no-graph`（`text.cpp:176` 里 cudaStreamSynchronize）。
