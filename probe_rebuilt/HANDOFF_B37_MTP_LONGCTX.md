# B37 — MTP 长上下文异常与引擎不确定性（2026-10-29 深夜）

## 1. 阈值二分结果：不是"长度阈值"，也不是"ctx 池大小"
| 语料 | prompt tokens | ctx | MTP dw1 输出 | 每轮接受率 | decode |
|---|---|---|---|---|---|
| tasks_ascii.txt | 12427 | 16384 | 干净英文 `2064 4816 488 513 9859 364` | 0.44-0.77 | 30.1-37.4 |
| tasks_a16k.txt | 16223 | 65536 | 垃圾起头 `27 96128 97426 29 198 760 1156 ...` | 0.154 | 24.04 |
| tasks_a16k.txt | 16223 | **17408** | 垃圾起头 `27 302 74 29 220 95793 1510 ...` | 0.154 | 23.82 |
| tasks_a24k.txt | 24186 | **32768** | **干净英文** `40 1044 1381 1304 15031 264 3019 310 ...` | 0.25 | 25.14 |
| tasks_a24k.txt | 24186 | 65536 | 垃圾 `97237 96147 96719 96123 96123 1510 8678 ...` | 0.25 | 25.36 |
| tasks_a32k.txt | 32263 | 65536 | 垃圾 `2 220 96021 95913 98194 198 550 ...` | 0.154 | 20.43 |
| tasks_ascii32k.txt | 45102 | 65536 | 纯垃圾 `104952 6115 97149 97237 ...` | 0.211 | 18.50 |
⇒ **同一语料 24K 在 ctx32768 干净、ctx65536 垃圾；16K 两种 ctx 都垃圾** ⇒ 排除"上下文长度阈值"与"KV 池大小"两个单因素假设。**run-to-run 不稳定**（16K 两次起头都是 `27` 但后续不同）。

## 2. 决定性对照：同位置 AR 与 MTP-verify 的 logits 不同（16K, ctx65536, no-graph）
- AR 首个 decode 位置（pos=16223）：`argmax=7289 val=11.375 ref5125=-0.412109`，top5 里 **7289 / 20459 / 33848 三个 token 的 logit 完全相等 = 11.3750（bf16 平局）**
- MTP 的 VF col=0 同位置：`argmax=321 val=12.000 ref5125=3.312500`
⇒ 差 3.7 个 logit 单位，**不是平局能解释的**；宽度>1 的 target verify 前向在 16K 给出与宽度=1 不同的分布。
⇒ 但同时说明：一部分 run-to-run 差异确实来自 **bf16 logits 平局 + 并行归约顺序**（无害），另一部分是真实数值差（有害）。两者必须分开，否则 A/B 全部失真。

## 3. 下一步（按优先级）
1. **先修确定性**：对同一 prompt 用 `NINFER_LOGIT_PROBE=1` 跑 3 次 AR，看是"平局换 argmax"还是"数值真的不同"；若数值不同，最小化到单个 prefill chunk（`--ctx 2048` 之类）做重复实验，拷问 prompt WMMA 内核的未初始化 smem / 归约顺序。
2. **再查 verify 路径**：16K 下对同一位置比较 AR(width=1) 与 verify(width=2) 的 logits（当前证据是二者不同）。重点怀疑 `small_t` 家族在 tokens=2 与 tokens=1 的 split/partial 归约不一致（`small_t.cuh:81-94 causal_small_t_default_splits`，>16390 走 480 keys/split，其余 256/128/64）。
3. 修好后重测 32K/128K MTP。

## 4. 复现命令
```
$env:NINFER_LOGIT_PROBE='1'; python probe_rebuilt/run_capture.py build/ninfer_mini_nordc.exe E:/ninfer-models/Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer --tasks tasks_a16k.txt --ctx 65536 --max-new 4 --kv rk4v4-e8 --no-graph
```
（probe 必须 --no-graph；`NINFER_MTP_DEBUG=1` 也必须 --no-graph）
