# 2026-11-03 build incident handoff

## key fact
The exe has never had a deterministic relation to the source tree: the lib is a mix of objs from many
days/flags/source generations. The historically fastest binary old6 (A563ED6F, 193,540,096 B) cannot
be reproduced from its snapshot sources.

## measured today (int4 rk4v4-e8, graph on)
- old6 A563ED6F        : 8K ~35.7 | 32K 31.7 | 96K 25.27 | 126K 22.91 | MTP dw2 74.8  (not reproducible)
- golden1 199,160,320  : 8K 33.35 | 32K 30.43 | 96K 24.27 | 126K 22.18 | MTP dw2 68.0
- golden5 (full lib)   : 8K 29.66 | 96K 22.28
- incremental 6017FFD8 : 96K 21.74 | 126K 20.72

## three structural defects
1. two compile entry points (compile_one.py single TU vs full_rebuild.py all TUs) drift apart.
2. lib member list is hardcoded (ninfer_hip.lib.pre_rcs.bak, 421 members): 16 freshly built objs were
   silently dropped, while 12 third-party objs (utf8proc, jinja) exist ONLY in that old list.
3. per-TU timeout was 900s; small_t.cu (defines causal_attention_split_capacity, the long-context split
   policy) takes >900s and had therefore never been recompiled - the lib kept an ancient object.

## fixed build logic
- build/_mklib3.py: main set = objs derived from ninfer/src (428), then add old-lib members not in that
  set (21) -> avoids duplicate symbols (ternary_dispatch) and missing third-party objects.
- full_rebuild.py: per-TU timeout 900 -> 5400s, workers 8 -> 4, TimeoutExpired no longer aborts the run.

## re-applied fixes (verified present in tree today)
1. ggml_bridge_vec.cuh: __constant__ kIq4TableWords[4] = {0xBFAD9881,0xF6EADDCF,0x26190D01,0x71594535};
   iq4_decode_sequential(q, tab, w); Decoder<IQ4_NL>/<IQ4_XS> kTableWords = 4.
2. q8_ksplit_mma.cuh:129 kStageCols = kTileCols (full-tile staging, fixes dflash2 V-segment stale smem).

## state / next
- production exe restored to old6 (fastest, same lineage as published pre-r6/pre-r7).
- reproducible base for future work: build/golden1.exe (199,160,320 B).
- every future change must be measured at BOTH 8K and 96K inside one base.

## todo
1. move all *.bak_* under ninfer/src into archive/baks/, archive temp build scripts/logs.
2. emit BUILD-PROVENANCE.json (flags, compiler version, 440 TU source sha256, obj manifest).
3. perf gate: 8K + 96K, reject builds deviating >2% from base.
4. yesterday's GDN IQ4 + dflash2 fixes live only in source, not in any snapshot or release.
## 2026-11-03 追加：obj 级对拍（决定性）
- 用 build/_dig.bat 重编 16 个候选 TU（15 个 rc=0；materialize.cu rc=1 跳过），build/_digcmp.py 掩时间戳与 11-03 库抽出的 422 obj 对拍：**same=380 / diff=42 / miss=0**。
- **decode.cpp 与 draft.cpp 的 obj 与 11-03 版逐字节相同** ⇒ 它们不是性能差异来源（源码 mtime 09-18/10-31，从未改动）。
- 42 个差异 = 15 个 ggml_vec + 11 个 ksplit 家族（均为头文件回退所致）+ 16 个其它：core_arena / core_paged_kv_cache / mini_main / execution_text / program_prefill / program_speculative_mtp / state_decoder_state / context_kv_materialize / dynamic_grouped_conv / linear_topk×3 / ggml_bridge.cu / gated_delta_net_recurrent / kv_cache_append_launch / launcher_paged_kv_window / launcher_speculative_round。
- state_decoder_state.cpp.obj 尺寸差最大（11-03 149,253 B vs 今天 169,502 B）⇒ 11-03 之后该 TU 源码又长大过（含后续 kvdt 改动），此项已不可回退到 11-03 之前的形态。
- 结论：old6 使用的 10-26 那一代 obj 从未落盘保留，**源码层无法复现 old6**；能复现的最好组合是 H6（8K 33.39 / 96K 22.20 / MTP 67.61）。
- 因此生产 exe 继续沿用 old6（193,540,096 B, A563ED6F...），它以二进制形式完好保存；后续优化必须在 H6 这类「可复现基座」上进行，并同时报 8K 与 96K 两格。
## 2026-11-03 追加二：old6 无法重组的硬证据（三次链接全部失败）
- H8：把 34 个 Nov-3 obj 换成 build_nordc\_lib_members\ 里的 **10-20 同代 421 个 obj**（lib 318,978,686 B）→ link 失败：undefined symbol gguf::quantize_vector_activation / vector_swiglu / quantize_matrix_activation / gather_columns / dequantized_product / dequantize_rows。
- H8b：排除 ggml_bridge 仍失败（同批符号）⇒ 这些符号由**当前代的 ggml_vec TU 定义**，旧代 vec(obj) 里不存在。
- H9：只把 15 个 ggml_vec 换成 **10-26 的 .debugoff.o 原件**（lib 321,505,912 B）→ 仍然同一批 undefined symbol。
- 结论（决定性）：**旧 vec obj 与当前调用方不在同一个 API 代**。要重组 old6 必须把「vec + 全部调用方」一起退回 10-26 那一代，而那批 obj 从未落盘、源码也已被后续改动覆盖 ⇒ 单靠现有磁盘内容**在物理上不可能拼出 old6**。
- 这与「源码丢失」无关：ninfer/src 440 个 TU 全在、7 个 release 快照全在、.bak 变体全在。丢的是 2026-10-26 14:20 那一刻的编译产物，而后续 API 演进让它们无法与当前树混链。
- 已确认可复现的最好组合仍是 H6（全量 10-26 头文件重编）：8K 33.39 / 96K 22.20 / MTP 67.61，对比 old6 35.72 / 25.41 / 78.50。
- 生产 exe 追认为 old6（193,540,096 B, A563ED6F...），本轮链接失败未污染。
## 2026-11-03 追加三：H6 无法重链（关键）
- h6/cur 两次链接都报同一批 undefined symbol（gguf::quantize_vector_activation / vector_swiglu / gather_columns / dequantized_product / dequantize_rows 等）。
- 原因：**定义这些函数的新 TU 不在 goldbak 的 422 成员名单里**。用旧名单装库必然缺符号；旧 obj 又提供不了它们。
- 因此唯一可链的完整集合是 _mklib3（428 个源码派生 obj + 21 个第三方补集，lib 356,747,968 B）⇒ 即 g5：8K 29.66 / 96K 22.28。
- 结论：今天能产出的二进制只有 g5 一档；H6(33.39) 是特定时刻的产物，其成员组合已无法再拼出。
- 后续优化必须以 g5 为基线（或直接对 old6 二进制无法改）。
## 2026-11-03 追加三：H6 无法重链
- h6/cur 两次链接报同一批 undefined symbol（gguf::quantize_vector_activation / vector_swiglu / gather_columns / dequantized_product / dequantize_rows）。
- 原因：定义这些函数的新 TU 不在 goldbak 的 422 成员名单里，旧 obj 也提供不了 ⇒ 用旧名单装库必然缺符号。
- 唯一可链的完整集合是 _mklib3（428 源码派生 + 21 第三方，lib 356,747,968 B）= g5：8K 29.66 / 96K 22.28。
- 链接失败会删除 exe，**每次链接前后都必须校验 build\infer_mini_nordc.exe 存在**，失败后立即从 build\old6.exe 还原。
- 后续优化基线只能是 g5（可重链）或 old6 二进制（不可改）。

## 2026-11-03 追加四：H10 = 归档 obj 422 + 新定义 80 个（502 成员）
- build/_mk10.py 装库成功，链接成功（LINK_RC=0），这是今天唯一既保留 11-03 老 obj 又能链通的组合。
- 实测 8K：prefill 943.5 / decode 32.48（A=32.20，g5=29.66，old6=35.72）。
- 96K 与 MTP 实测在 build/_h10.out。
- 产物 build/H10.exe；生产 exe 已还原 old6。

## 2026-11-03 追加五：H10/H11 实测 + nm 排查死路
- H10（422 归档 + 80 补符号 obj，502 成员）：8K 32.48 / 96K 21.79 / MTP 69.75。
- H11（H10 再换新编译 vec 内核）：8K 32.35 / 96K 21.86 / MTP 70.78。
- 目标 old6：35.72 / 25.41 / 78.50。g5 全量同源：29.66 / 22.28。
- 结论：用旧 obj 可把 8K 从 29.66 拉回 32.4（+9.5%），但不足；新旧 vec 无可测差异 ⇒ 损失不在 vec 家族。
- build/_nm.py 扫描 80 个补集 obj 找 6 个缺失符号定义：全部 0 命中（llvm-nm 对该批 obj 可能不适用，需换 llvm-objdump -t 复验）。
- 下一步 H12：用 llvm-objdump -t 重新定位符号定义所在 obj，把补集从 80 缩到最小必要集，再测三格。
