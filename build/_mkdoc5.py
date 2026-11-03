import io
base = 'D:/ninfer-hip-migrate/releases/ninfer-hip-0.1.0-pre-r5/docs/'
p = base + 'CHANGELOG.md'
t = io.open(p, encoding='utf-8').read()
t = t.replace('# CHANGELOG' + chr(10) + chr(10), '# CHANGELOG' + chr(10) + chr(10) + "## 0.1.0-pre-r5 — 2026-11-01\n\n只改 prefill attention 的 int4 K 反量化路径，不改任何 decode 数值路径（decode 实测持平 ±0.5%）。\n全量 10 臂回归通过，正确性 4 处 needle 全中。**本版未发布**：按约定等 prefill 追平 llama.cpp 再发。\n\n### 性能\n- **int4 K 的反量化从「每 warp 各做一遍」改成「每 CTA 每 ki 做一遍」**：\n  `prompt_bf16_wmma.cuh` 新增 4 KiB 双缓冲 smem 窗口 `kt`（`kCausalPromptWmmaKtBytes = 2*Bc*16*2`），\n  128 线程按 `key_local = tid>>1`、`dhalf = (tid&1)*8` 一次写满 64 keys × 16 dims，\n  QK 的 B 片段由此从「4B code 散读 + 2B scale 散读 + 8 次标量反量化」变成**一条 16B LDS**。\n  smem 预算：Vt 32 KiB + Ps 8 KiB + q_i8 16 KiB + q_scale 0.5 KiB = 57,856 B，加 kt 后 61,952 B ≤ 64 KiB 上限。\n  实测 prefill：8K 848→**861**、32K 610→**663**（+8.7%）、48K 505→**556**、64K 442→**479**、\n  96K 346→**377**、126K 222→**318**（该档 KV 已落系统内存，原来 4 路冗余 K 读全压在 PCIe 上，故涨幅最大）。\n\n### 等价性\n- 公式与 bf16 舍入完全不变 ⇒ 用 token 序列当门禁：32K 的 `===IDS long===` 改前改后逐 token 相同，\n  126,306 token needle 改前改后都是 `K8M2Q9`。\n\n### 否定结论（省下以后重试的时间）\n- int4 K 反量化打包成 bf16x2（每字节一对 + `__floats2bfloat162_rn`）：32K 600.1 / 64K 428.8，**慢 2~3%**；\n  编译器本来就会合并两次 `__float2bfloat16_rn`。\n- `#pragma unroll 2 → 4`（ki 循环）：32K **528**（慢 13%，寄存器溢出），已回退；反量化移出循环后值得再试一次。\n\n", 1)
io.open(p, 'w', encoding='utf-8').write(t)
p2 = base + 'PATCHLIST.md'
t2 = io.open(p2, encoding='utf-8').read()
anchor = '## ops/softmax_attention/dense/causal_cache/decode_t1_simt.cuh'
ins = "## ops/softmax_attention/dense/causal_cache/prompt_bf16_wmma.cuh  （prefill 的 WMMA attention，pre-r5）\n- **KInt4 的 K 协作反量化**：新增 `kCausalPromptWmmaKtBytes`（4 KiB 双缓冲 smem）并在 ki 循环开头\n  `if constexpr (KInt4)` 协作暂存一个 K tile（`key_local = tid>>1`、`dhalf = (tid&1)*8`），\n  QK 的 B 片段改为 `uint4 LDS`（`kt[(ki&1)*Bc*16 + key_local*16 + d_half]`），每 ki 一次 `__syncthreads()`。\n  数值与逐 warp 重算版本逐位相同。收益：prefill 32K +8.7% / 48K +10% / 64K +8.5% / 126K +43%。\n- Q 侧 int8 往返、`Ps` 用 bf16、`kt` 未做 bank swizzle（下一轮）。\n- 回滚点：`.bak_kstage_20261105`（同目录，44,437 B 原文件）；`prompt.cu.bak_kstage_20261105`。\n\n"
assert anchor in t2
t2 = t2.replace(anchor, ins + anchor, 1)
io.open(p2, 'w', encoding='utf-8').write(t2)
print('OK')