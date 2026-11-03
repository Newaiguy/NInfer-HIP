# B35 — MTP 接受率 0 的根因：multi-token SIMT attention 两个软最大化 bug（2026-10-29）

## 结论（最重要的两行代码）
文件 `D:/ninfer-hip-migrate/ninfer/src/ops/softmax_attention/dense/causal_cache/decode_t1_simt.cuh`

### Bug 1：分数累加器的初值把每个有效 key 都污染成 -inf（:395，原 :195，2026-10-03 起就存在）
```cpp
// 错的（-inf + finite == -inf，整条链恒为 -inf）
for (int r = 0; r < QR; ++r) s[r] = -CUDART_INF_F;  // padding no-pollute
// 对的
for (int r = 0; r < QR; ++r) s[r] = (key < split_end) ? 0.0f : -CUDART_INF_F;
```
后果链：s 恒 -inf → shfl 归约仍 -inf → `bmax=-inf` → `alpha=exp(-inf - -inf)=NaN` → `l=NaN`
→ `small_t.cuh:264 (head_l > 0.0f) ? numerator / head_l : 0.0f` 写出**精确的 0.0f**。
这就是「MTP 注意力输出恒 0 / ||a||=0.000」这个长期谜题的根因。
只有 padding warp（key >= split_end）才应该保持 -inf，而且它已被
`if (kb + w < split_end)` 的 bmax/bs 循环排除。

### Bug 2：在线 softmax 的最大值没有换到缩放域（:511-518）
```cpp
// 错的：bmax 用原始点积，bs/p 用缩放后的分数，量纲不一致 → exp 全部下溢到 0
bmax = fmaxf(bmax, s_batch[r][w]);
bs += __expf(s_batch[r][w] * scale - bmax);
// 对的
bmax = fmaxf(bmax, s_batch[r][w] * scale);
bs += __expf(s_batch[r][w] * scale - bmax);
```
修复前实测：`bmax=27.477600 bs=0.000000 l0=10179764 o00=72237`（量级完全错）；
修复后：`bmax=1.717350 bs=2.929178 l0=147.33 o00=-0.7335`（正常）。

## 设备侧探针（保留在源码里，NINFER_SIMT_DBGP=1 门控，simt_skip_attn==2 表示打印但不跳过）
`[simt-dbg]` / `[simt-peek]` / `[simt-loop]` / `[simt-k]` / `[simt-smax]` / `[simt-upd]` / `[simt-dbg2]`
- `[simt-loop] kb=0 key=0 end=512 flags=0001 warps=8 batch=8` → flags 顺序 (KQ4)(KFp16)(KFp8)(KInt4E8)，KInt4E8=true
- `[simt-smax] bmax=1.717350 bs=2.929178 sb0=19.734015 sb1=-10.733006 scale=0.062500`
- `[simt-dbg2] m0=3.000339 l0=147.330795 o00=-0.733547 o07=2.979131`
- `[mtp-tdbg] ||a||=0.190 ||gate||=454.286`（修复前恒为 0.000）

## 效果（tasks_ascii.txt, prompt=12427, ctx16384, int4 rk4v4-e8）
- 修复前：每轮 accepted=0，`||a||=0.000`，decode 16.05 t/s（净亏）
- 修复后 no-graph dw1：round2 `drafts 1040 == target 1040` ✓、round3 `1156 == 1156` ✓，
  5 轮里 2 轮接受（≈40%），decode 29.98 t/s
- AR 基线（同语料 graph on）：decode 30.84 t/s, prefill 784.9

## 构建链铁律（本轮的第二个大坑）
1. **`swap_lib.py:44-48` 先打印 "swapped" 再判断 returncode**，`llvm-ar r` 失败会被静默吞掉
   （多半是引擎进程占着 `build_nordc/ninfer_hip.lib`）。改了代码但 exe 行为不变时，第一件事就是
   `python -c "print(open('build_nordc/ninfer_hip.lib','rb').read().count(b'你的新字符串'))"`
   校验字符串真的进了 lib 和 exe。`build/_rebuild.bat` 已内置这两次校验。
2. **反斜杠路径在本机会偶发 GetFileAttributesW → ERROR_FILE_NOT_FOUND**（同一文件用 `/` 或通配符就能找到，
   `dir build\x.exe` 报 Not Found 而 `dir /b build\*.exe` 能列出来）。`run_capture.py` 已加
   `sys.argv[1].replace("\\", "/")` 归一化。
3. **PowerShell 的 `>` 重定向写出 UTF-16LE**，日志必须用 `cmd /c "... > file 2>&1"` 接，
   或者读的时候 python 以 utf-16 打开。
4. `NINFER_MTP_DEBUG=1` 在 graph capture 下会崩（`mtp.cpp:208 cudaStreamSynchronize ... hipErrorStreamCaptureUnsupported`）。
   要在 graph on 下看接受情况，用 `NINFER_MTP_TRACE=1`。

## 待办（按优先级）
1. verify 的列 0 argmax 与 AR 不一致：dw1/dw3 的 `target_tokens: 8678 12 198 49276` 首列是 8678，
   而纯 AR 首 token 是 40（同一次会话另一次是 2064）→ **AR 自身在不同 run 之间给出不同首 token**，
   先确认这是不是真·非确定性（`build/_d_ar1/_d_ar2` 两次同参数对比）。
2. MTP 的 draft 链仍然退化（`drafts 20 20 20`、`63 42181 63`），修好 head 质量后 dw>1 才有收益。
3. 修好后重测 32K/128K 的 decode，目标 kvmem 的 37.04 / 27.34。
