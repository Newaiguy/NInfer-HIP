NInfer-HIP 0.1.0-pre-r7 — 调试探针清理 + 四项回归复测

## 本版做了什么
- **清干净全部调试探针**（用户要求，防止隐性污染）：
  - `linear_topk.cpp` 移除 `NINFER_LTK_RDBG` 整块（54 行 `[ltk-ptr]/[ltk-scan]/[ltk-logits]`）。
  - `draft.cpp` 移除 `trunk_dbg` / `pstat` / `prop_dbg` / `prop_ent` 全部调试块（-5,779 B）。
  - 其中 `trunk_dbg` 块内曾用 `cudaMemsetAsync(value_flat, 0x3F, ...)` **把 V 张量灌成垃圾**，属于会改变数值的探针，本版一并移除。
- 保留的 `[ltk-profile]` 两处是真错误路径（紧跟 `throw`），不是探针。

## 复测（探针清理后，与清理前逐项一致，IDS 逐 token 相同）
| 场景 | prompt | prefill | decode |
|---|---|---|---|
| AR 8K | 2,845 | 849.3 | 36.52 |
| AR 32K | 31,483 | 749.0 | 31.69 |
| MTP dw2 | 2,845 | 852.9 | **74.61** |
| 126K needle | 126,306 | 363.8 | 20.72 · 输出 `K8M2Q9` ✅ |

## 引擎
`bin/ninfer_mini_nordc.exe` — 193,910,272 B
sha256 `f1de74ae1c279be5420707127fe86b38dc07f6d4b166eb0b14f470998ccd9a3c`

## 怎么用
```
run_capture.py ninfer_mini_nordc.exe <artifact> --tasks tasks_xxx.txt --ctx 8192 --kv rk4v4-e8 --spec mtp --draft-tokens 2
```

## 仍然不可用 / 已知限制
- prefill ≥64K 仍落后 llama.cpp（65K 0.64×、126K 0.55×）；纯 decode 领先 1.4-2.5×。
- MTP 真实文本约 1.5×（上表 74.6 是计数语料的最好口径）。
- dflash2 正确但只有 12.8-14.9 t/s，暂不作为提速路线。
- int8 KV 非确定性、fp8 QK 为未移植桩、256K 需 KV 流式换入。

## 三条硬规则
1. `--ctx` 只开到「prompt + max_new」需要的最小值——65K 提示用 ctx65536 比 ctx131072 快 1.9×。
2. `--draft-tokens` 只用 2；真实上下文 ≥100K 时关掉 MTP。
3. 绝不对卡在 GPU 上的引擎进程用 Stop-Process。

详见 `docs/VALIDATION.md`、`docs/PERF-CAPACITY.md`、`VERSION.txt`。