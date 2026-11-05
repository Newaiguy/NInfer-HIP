# Leg B — 主机 working-set 长上下文（设计定稿）

目标：逻辑上下文可达 262144，显存里的 KV **只在 188K token 以内常驻**；超出的旧页放主机侧，
按策略换入换出。不改 KV 精度（rk4v4-e8，16 KiB/token），不降低常驻部分的质量。

非目标：不是「全注意力 262K」。超出常驻窗口的 key 默认不参与注意力（检索式），
语义与 llama.cpp kvmem 的 method=retrieval 一致，需在 API 层标注。

## 已经存在的地基（不要重写）
- `infer/src/models/qwen3_5/program/storage/kv_store.h:1659` — `physical_page(handle, logical_page)`：
  逻辑页 → 物理页的完整间接层，含 memberships。
- `infer/src/core/paged_kv_cache.h` — 分页 KV，`kPagedKVPageSize = 64`（页 = 64 token = 1 MiB）。
- `infer/src/models/qwen3_5/program/storage/host_kv_store.h:52` — `HostKVExtentStore`：
  已实现主机侧 extent 分配 + 逻辑页副本 + 释放标记，注释明确「无 checkpoint / retention /
  scheduling policy」⇒ 缺的正是策略层。
- `infer/src/runtime/engine/context_cache/{resource_manager,materialization_planner,shared_capture_planner}.h`
  — 多会话共享前缀与 pressure 规划器，已有 `pressure_spill_pages` 统计口径。
- `infer/src/models/qwen3_5/program/planning/startup.cpp:116` — `physical_pages = plan.main_page_groups`
  与 `logical_pages = page_count(capacity)` **本来就是两个独立量**，物理 < 逻辑无需新机制。

## 缺的三件
1. **策略层**：决定哪些逻辑页常驻。建议 resident 集合 =
   sink（前 `kSinkPages` 页，默认 4 = 256 token）+ 尾部窗口（最近 `kResidentWindowTokens`）。
   中间页按页 LRU 出栈到主机；命中再换入。策略放在
   `program/planning/pressure.cpp` 旁边新增 `working_set_policy.cpp`，由 planner 注入。
2. **搬运**：出栈/换入的 D2H/H2D。复用 `core/transfer_work.h` + `host_kv_store.h` 的 extent，
   在 chunk 边界做（prefill 每 chunk 结束、decode 每 k 步），避免打断 graph capture
   （capture 中的 stream 不能 record event）。
3. **注意力范围**：decode/prefill 的 key 枚举要按「常驻页列表」而不是连续 [0, n)。
   入口：`ops/softmax_attention/dense/causal_cache/small_t.cu:92-119`（splits 切分）、
   `prompt.cu:97`（prefill grid）。最小改法：给 kernel 传 `resident_page_ids[]`，不改数学。

## 实现顺序（每步可独立验收）
- **B1 规划**：capacity 与 resident 解耦。`--ctx 262144 --resident-tokens 188416`，
  plan dump 出现 `resident_pages < logical_pages`；小 prompt 全命中常驻，速度与今天一致。
- **B2 全命中正确性**：resident ≥ 序列长度时，输出与全常驻**逐 token 相同**（gate 三臂不变）。
- **B3 出栈**：超出窗口时把最旧页 D2H，注意力跳过它们；构造 >188K 的输入验证不报错、不崩。
- **B4 换入**：retrieval 策略（sink + 尾部 + 最近 user span）选页换回，测 96K/188K/262K 三档速度与
  质量抽样（同 prompt 与全常驻对比，人读关键句）。

## 风险与判据
- GDN 线性注意力状态与序列长度无关（0.673 GiB 固定），**不需要**参与换页；但会话恢复时必须一起存。
- 质量：超出窗口的 key 不参与注意力 ⇒ 长文档末尾任务需实测；不达标就把 resident 窗口调大，
  或退化为「全驻留到 188K 为止」并对外声明容量上限。
- 速度预期：resident 188K 时 decode ≈ 22-23 t/s（今天 163840 = 35.1 t/s 是在 6K 实际长度下测得，
  长度真到 188K 时注意力约 28 ms）。262K 逻辑长度、188K 常驻 ⇒ ≈ 20 t/s。
- 常驻上限随环境漂移 ~0.4 GB（见 OPTIMIZATION-LOG），resident 默认值必须由容量规划算出，
  不能写死 188416。

## 当前状态
- Leg A 结论：int4 KV 全驻留 262K 算术上不可能（权重 10.973 + KV 4.0 > 预算 14.8 GiB）。
- 已发布容量护栏（commit b873d1c）：超出可用预算的 `--ctx` 快速失败并给建议上限。
- B1 尚未开始。

## 甯搁┗绐楀彛鍙栧澶э紙2026-11-05 瀹氾級

娉ㄦ剰鍔涙垚鏈甯搁┗ token 鏁拌繎浼肩嚎鎬э紙娑堣瀺瀹炴祴锛?K = 1.47 ms锛?6K = 14.01 ms 鈬?0.146 ms/1K锛夛紝
鍏朵綑鍥哄畾鎴愭湰 8K 澶?28.54 ms 鈭?1.47 = 27.07 ms锛?
| 甯搁┗ | 娉ㄦ剰鍔?| 姣忔 | decode | 鏄惧瓨 |
|---|---|---|---|---|
| 32K | 4.9 ms | 32.0 ms | 31.3 t/s | 0.5 GiB |
| 64K | 9.5 ms | 36.6 ms | 27.3 t/s | 1.0 GiB |
| 96K | 14.0 ms | 41.1 ms | 24.6 t/s锛堝疄娴?24.90锛?| 1.5 GiB |
| 128K | 18.6 ms | 45.7 ms | 21.9 t/s锛堝疄娴?22.86锛?| 2.0 GiB |
| 188K | 27.4 ms | 54.5 ms | 18.3 t/s | 2.9 GiB |

妯″瀷涓庡疄娴?96K/128K 涓ゆ。鍚诲悎锛埪?%锛夛紝鍙綔涓洪€夊瀷渚濇嵁銆?
缁撹锛?*榛樿甯搁┗ 128K**銆傝姳 2.0 GiB 鏄惧瓨鎹?22 t/s锛岀鎶ゆ爮锛堥绠楃害 173K token / 3.81 GB 杩愯鏃讹級杩樻湁
0.6 GiB 浣欓噺锛屼笉鍙?卤0.4 GB 婕傜Щ褰卞搷锛?28K 甯搁┗瑕嗙洊 262K 閫昏緫涓婁笅鏂囩殑 49%锛岃川閲忔槑鏄惧ソ浜?32K 甯搁┗銆?64K/96K 浣滀负鏇村揩鐨勫彲閫夐」锛?7.3 / 24.6 t/s锛夛紝鐢?--resident-tokens 鎺у埗锛岄粯璁ゅ€间粛鐢卞閲忚鍒掔畻鍑恒€?

## W2 measured results (2026-11-05, build/infer_mini_nordc.exe 190,562,304 B)

Sliding window now runs end-to-end. Key points:

1. **Positions must be compacted for attention.** `small_t.cuh:222` derives the decode scan
   length from `positions[tokens-1]`; feeding absolute positions means scanning the whole cache
   even when only `tv` pages are resident. `TextContext::attention` now subtracts
   `g_ninfer_kv_window_base_tokens` and feeds the compact positions to the attention op.
   RoPE still uses absolute positions (relative distance is preserved under translation).
2. **CUDA graph must be off in windowed mode.** The capture happens with base=0, so the
   compact-position branch is baked at capture time and replays as full-length scans.
   `normalize_engine_options()` clears `use_cuda_graph` when `NINFER_RESIDENT_TOKENS` is set
   and smaller than `max_context`.
3. Slide happens at the prefill chunk commit boundary (`ensure_kv_window`), not in
   `ensure_sequence_kv_mapped` (that one runs once, before any page exists).

| workload | resident window | prefill t/s | decode t/s | token IDs |
| --- | --- | --- | --- | --- |
| 98,155 tok | full (98K) | 424 | 24.90 | 16 11 220 17 11 220 18 11 (baseline) |
| 98,155 tok | 32K | 571.6 | **29.15** | same as baseline |
| 98,155 tok | 8K | 844.5 | **33.02** | same as baseline |

Default path (no env var) is unchanged: 8K gate 35.42 / 936.6, GATE PASS.

Lesson: `probe_rebuilt/compile_one.py` can fail while its wrapper still prints rc=0-ish tails;
always grep the compile output for `error C`/`error:` before packing the lib, otherwise the
link silently reuses the previous object and every measurement is a lie.

## W2 implementation status (done)

Pipeline now working end to end on `build/infer_mini_nordc.exe`:

| piece | file | note |
| --- | --- | --- |
| window advance | `infer/src/models/qwen3_5/program/storage/context.cpp` `ProgramImpl::ensure_kv_window` | called at prefill chunk boundaries (`prefill.cpp:1091`) and inside `commit_sequence_kv` (decode steps) |
| page slide | `infer/src/models/qwen3_5/program/storage/kv_store.h` `slide_prefix_pages` | drops the oldest pages, rewrites the row table, moves `window_base_tokens` |
| compact coordinates | `infer/src/models/qwen3_5/execution/kv_window.h` `g_ninfer_kv_window_base_tokens` | `text.cpp` feeds `positions - base` to attention; RoPE keeps absolute positions |
| capacity vs residency | `infer/src/models/qwen3_5/program/planning/startup.cpp` / `runtime/engine/model_instance.cpp` | `NINFER_RESIDENT_TOKENS` sets physical pages independently of `--ctx` |
| admission | `planning/pressure.cpp`, `planning/request_plan.cpp` | window mode clamps page demands and entitlement to the resident pool |
| graph | `runtime/engine/model_instance.cpp` `normalize_engine_options` | windowed sessions force `use_cuda_graph = false` |

Measured (`--kv rk4v4-e8`, GATE PASS on the default path):

| workload | resident | prefill t/s | decode t/s |
| --- | --- | --- | --- |
| 98,155 tok | full | 424 | 24.90 |
| 98,155 tok | 32K | 571.6 | 29.15 |
| 98,155 tok | 8K | 844.5 | 33.02 |
| 151,743 tok | 128K | 326.6 | 21.97 |
| 151,743 tok | 32K | 557.1 | 30.45 |

Token IDs stay identical to the full-context baseline whenever the resident window covers the
whole prompt, and a decode-time slide was verified in isolation
(`[win] slide -> base=64 (abs_end=2881)` during a 62-token MTP generation, no error, 75.99 vs
77.2 t/s unwindowed).

Remaining (not started): W3 page-level D2H/H2D archive so evicted pages can be recalled,
W4 Mean-K retrieval + graph propagation, W5 CLI flag (`--resident-tokens`) and a dual-gate
(quality + speed) harness. Right now an evicted block is simply gone from the attention range.
