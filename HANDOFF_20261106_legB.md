# HANDOFF 2026-11-06 — Leg B（常驻窗口 + 检索召回）交接

## 1. 一句话现状
长上下文**能跑、头部信息保得住、内核地基已通**；kvmem 完整版还差 **W3 块归档** 与 **W4 检索选块**。
HEAD = `95ee41a`（工作树干净）。默认路径 GATE PASS：8K decode 35.18 / 96K 24.97 / MTP 81.02。

## 2. 代码位置（全部相对 `D:\ninfer-hip-migrate`）
- 源码 `ninfer/src`、`ninfer/include`（注意 include 下是 `ninfer/`，不是 `infer/`）。
- 构建产物目录 `build`（无 n）；obj 在 `build_nordc`。
- 模型 `E:/ninfer-models/Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer`。
- 关键文件：
  - 窗口滑移：`ninfer/src/models/qwen3_5/program/storage/kv_store.h:1537` `slide_prefix_pages`（sink 参数在第 4 位）。
  - 滑移决策：`ninfer/src/models/qwen3_5/program/storage/context.cpp:1492` `ensure_kv_window`，调用点 `:1513-1526`。
  - 压缩坐标：`ninfer/src/models/qwen3_5/execution/kv_window.h` 的 `g_ninfer_kv_window_base_tokens`（= shift，绝对位置 − shift = compact）。
  - 注意力位置：`ninfer/src/models/qwen3_5/execution/text.cpp:1751`（compact positions）、`:2969`（chunk visible）、`:3166`（MTP ar_visible）、`ScopedKeyPositionMap`（文件中部，RAII 发布槽位映射）。
  - 内核：`ninfer/src/ops/softmax_attention/dense/causal_cache/small_t_i8.cuh`（`key_pos`/`slot_count` 已支持任意槽位置换）、`launch.h` `CausalSmallTInvocation::key_position_map`、`key_position_hook.h`。
  - 归档原语（现成）：`ninfer/src/core/paged_kv_cache.cpp:595` `copy_to_host` / `:636` `copy_from_host`；`kv_store.h` `attach_host_replica:719 / dematerialize:762 / can_drop_device_replica:508`；样板 `program/transactions/materialization.cpp:1147 / :1018`。
  - 准入：`program/planning/pressure.cpp:2580` `isolated_request_feasible`（窗口模式已 clamp）、`program/planning/request_plan.cpp:262`（entitlement 按常驻窗口）。

## 3. 已完成（有数据）
- **W1 容量解耦**：`NINFER_RESIDENT_TOKENS` 让逻辑容量（--ctx）与物理页数分离，`--ctx 262144 --resident 131072` 可跑；262144 全常驻在本卡**数学不可行**（权重已超「预算−KV」）。
- **W2 窗口**：chunk 边界滑移 + sink 前缀（`NINFER_SINK_TOKENS`）。98155 tok + sink2048 + 尾8192：prefill 841 / decode 33.18，输出与全上下文**逐 token 相同**；仅尾窗则跑偏。
- **内核地基**：decode 内核不再假设「槽位==位置」，接受任意槽位映射；单位序下 ID 串与改动前一致（29206 tok → `760 1970 369 2972 22 37 18 42 24 48 159034 248046`，33.29 t/s）。
- 关键实测：151743 tok + 172032 窗 = prefill 322 / decode 21.34。

## 4. 下一步（一条铁路，按序做，不要分叉）
1. **W3-a 归档**：在 `kv_store.h:1549-1558` 的两个循环**之前**加 `NINFER_KV_ARCHIVE` 门控的 D2H：对 `[keep_prefix, keep_prefix+drop_pages)` 逐页复制到 pinned host 缓冲，记录绝对 token 区间；复用 `can_dematerialize` 判据，绝不在释放后复制。
   验收：29206 tok/常驻 8192 跑通、ID 不变、速度不变、归档页数=滑移页数。
2. **W3-b 换入**：按需求把归档页 H2D 回同一/新槽位，重建页表行（`tables_->publish`），并让 `ScopedKeyPositionMap` 发布真实置换（非单位序）。
   验收：故意构造「sink 段 + 少量召回块」布局，输出应优于纯尾窗。
3. **W4 检索**：Mean-K 打分（pre-RoPE K 的块均值）× 全部注意力层 × query head → 页维 softmax → 跨层/头平均 → 选 top 块；再接一跳图传播（alpha 0.2，相邻 0.05 / 出边 0.1 / 跨消息 0.25）。默认 sink 12288 + recent 1024，query span 取最后一条 user 的 512 token。
   验收：`tasks_needle_mid.txt`（口令埋在中段）能答对；96K decode 速度不劣于纯尾窗。
4. **W5 双门**：CLI 暴露 `--resident-tokens / --sink-tokens / --archive-mib`，与旧路径互不影响；四格 GATE(TOL 0.03) 必须 PASS。

## 5. 构建与测试（照抄，别自创）
- 单 TU：`python probe_rebuilt\compile_one.py models/qwen3_5/execution/text.cpp`（src_rel 相对 `ninfer/src`）。
- 打包：`python build\_mklib3.py`（428 src + 21 extra = 449 obj）。
- 链接：`$env:NINFER_NORDC="1"; python probe_rebuilt\link_exe.py` → `build\infer_mini_nordc.exe`。
- 跑测：`python probe_rebuilt\run_capture.py build\infer_mini_nordc.exe <model> --tasks <f> --ctx N --max-new M --kv rk4v4-e8`。
- 门禁：`python build\_gate.py --arms 8k,96k,mtp`。

## 6. 坑（踩过的，别重踩）
- `compile_one.py` **失败也返回 0**：必须落盘日志 + 数 `error:`（`PYTHONIOENCODING=utf-8`，否则 GBK 打印崩）。
- 改 `kv_store.h` 的结构体/内联实现 → 必须**全量重编**，否则 obj ABI 不一致，运行期报 `KV address space is not reservable`。
- 进程级 hook（`g_attention_key_position_map`）配 arena 复用 → 必须 RAII 限定 launch 作用域，`slot_count` = **已提交 compact frontier**，不能给窗口容量。
- 窗口模式下 CUDA graph 必须关（`normalize_engine_options` 已处理），否则捕获期 base=0 被烘死。
- `Tensor` 在文件作用域需写 `ninfer::Tensor`。
- 单跑 4-5 分钟，必须后台 job；两个 run 并发会污染计时。

## 7. W3 归档：已定方案（接手直接从这写）
- 选**原始字节归档**，不改逻辑页状态机：滑出页 D2H 到 pinned host 缓冲 + 绝对 token 区间索引，召回时再 H2D 回新页并重发布页表行。
- 不选逻辑副本路线（`attach_host_replica` + `dematerialize`）的原因：`kv_store.h:764` 的 `dematerialize` 强制要求 `host_replica==false`，走那条要先改页状态机，出错面大。
- 现成样板在 `ninfer/src/models/qwen3_5/program/transactions/materialization.cpp:1147`：
  `pages.physical_pool().copy_to_host(source, host_kv_extents->writable_view(*backup), device.transfer_stream);`
  （同文件 `:1018` 是反向 copy_from_host 批量恢复）。
- 取物理句柄：`KVAddressSpaceStore::physical_page(handle, index)`（`kv_store.h:1709`）／`physical(LogicalKVPageHandle)`（`:392`）。
- 插入点：`context.cpp:1513` 调 `slide_prefix_pages` **之前**，遍历将被释放的 `[sink_pages, sink_pages+drop)` 页先 D2H；复用 `kv_store.h:1549` 的 `can_dematerialize` 判据，绝不在释放后复制。
- 环境开关：`NINFER_KV_ARCHIVE=1`（默认关）。第一验收点 = 归档页数 == 滑移页数、29206 tok/常驻 8192 的 ID 串不变、速度不变。

## 8. 红线（用户要求）
- 只认 ≥ old6（8K 35.72 / 96K 25.33 / 128K 22.38 / MTP 78.50）或明确的可解释差距；33.x 不算成果。
- 四格 GATE 不许回退；源码随时可回退（git + tag + zip 快照）。
- GitHub 发布需单独授权。

## 9. W3-a 归档：已完成（2026-11-06，commit 1d49079）

实现位置（**没有改 `kv_store.h`**，所以只重编了 1 个 TU + 1 个新文件）：
- 新模块 `ninfer/src/models/qwen3_5/program/storage/kv_archive.{h,cpp}`：进程级 `KVArchive`，
  自建独立 `HostKVArena`（pinned，默认 2048 MiB），FIFO 驱逐（驱逐前 `cudaStreamSynchronize`）。
- 挂接点 `context.cpp:1519-1534`，在 `slide_prefix_pages` **之前**：用 `physical_page(handle, page)`
  取 `[sink_pages, sink_pages+drop_pages)` 的物理句柄，`physical_pool().copy_to_host(...)` 异步 D2H。
- 绝对坐标（踩过的坑）：`window_base_tokens` 只累计**被滑走的页**，尾部真实起点要加 sink，
  所以首个被丢页的绝对 token = `sink_pages * kPagedKVPageSize + current_base`。
  早期按 `shift + sink_pages*page` 算会让第 1 块与第 0 块**重叠 2048 token**。

验收（`tasks_needle.txt`，98215 tok，`--ctx 262144 --resident 10240 --sink 2048`）：
- 归档块 86 == 滑移次数 86；归档页 1407 == 90048/64 ✓
- 块区间连续无重叠：`[2048,5120) → [5120,6144) → [6144,7168) → …`
- 归档开/关 ID 串**逐 token 相同**：`45 669 24312 10846 8006 5434 12 19 19 22 16 248046`
- 速度无回退：prefill 801.997 → 800.446；decode 33.14 → 33.62（11 token，噪声内）
- 三格 GATE（8k/96k/mtp）PASS。

复现命令：`cmd /c build\_arch128.bat`（A 关 / B 开，各自落 `build\_archA128.txt` / `_archB128.txt`）。

**下一手直接做 W3-b**：`KVArchive::blocks()` 已有 `{allocation, begin_token, pages}`，
换入用 `DeviceKVPagePool::copy_from_host(HostKVAllocationConstView, span<const DeviceKVPageHandle>, stream)`
（`paged_kv_cache.cpp:636`），目标槽位要新分配逻辑页、重发 `tables_->publish`，并让
`ScopedKeyPositionMap` 发布**真实的**槽位→位置映射（不再是单调 identity）。

## 10. W3-b 换入（召回）已落地并验收

提交 a98f832。开关默认关，不影响既有路径。

**做法**：滑移后把槽位 [sink_pages, sink_pages+n) 让给一个归档块。这批槽位正是下一次滑移会丢掉的那批页，所以容量代价为零。内核本来就按槽位映射判因果性，而归档的 K 在写入时已按**真实绝对位置**做过 RoPE，所以召回块的注意力分数等于全上下文里的分数——槽位号只决定可见性，不改旋转。因此**没有改内核、没有改 key_pos_map、没有改页表**，只做 H2D。

**两个真 bug（都是顺序问题）**：
1. 归档在第一次换入后冻结。slide 路径会跳过召回区（换入后那里放的是异地 range），而 skip == drop 使该路径什么都不归档，换入本身也没索引它顶掉的内容。改为**先驱逐再填充**：换入前把目标槽位按真实绝对标签归档，并加 high-water mark 防止连续滑移重复拷同样的 100+ 页（否则每次 128 MB、77 次 ≈ 10 GB 白拷）。
2. error: Paged KV H2D geometry or extent is inconsistent，在第一次 arena 驱逐时出现。
ecall_pages() 在 rchive(evicted) **之前**解析 host 视图，而那次归档恰好释放并复用同一批分配 → 悬垂视图。改为归档之后再解析来源；目标块若已被驱逐就返回空、窗口保持原样。

**验收（98k token 文档，needle 在约 50%）**：窗口 20480 + sink 2048。
- 不召回：99143 96483 96622 95726 97374 106309 95761 4960 5692 220 15 248046（答不出）
- 从 token 45056 召回 112 页：45 669 24312 10846 8006 5434 12 19 19 22 16 248046 —— 与 needle 常驻 sink 时的参考答案**逐 token 相同**
- 对照：从错误偏移召回，输出退回不召回的结果
- GATE PASS：8k 35.36 / 96k 24.90 / mtp 80.09，无回退

**跑法**：
`
set NINFER_RESIDENT_TOKENS=20480
set NINFER_SINK_TOKENS=2048
set NINFER_KV_ARCHIVE=1
set NINFER_KV_ARCHIVE_MIB=4096
set NINFER_KV_RECALL_PAGES=112
set NINFER_KV_RECALL_TOKEN=45056
python probe_rebuilt\run_capture.py build\infer_mini_nordc.exe <model> --tasks tasks_needle_mid_q.txt --ctx 262144 --max-new 16 --kv rk4v4-e8
`
任务文件 	asks_needle_mid_q.txt：needle 移到文档中部（字符偏移 202443，约 token 49120），尾部只留口令问题。	asks_needle_mid_txt.txt 无 ###ID 头，会被解析成 	asks: 0，别用。

**下一步（W4）**：把 NINFER_KV_RECALL_TOKEN 这个手填区间换成自动选块——Mean-K 打分（pre-RoPE K 块均值 × 注意力层 × query head → 页维 softmax → 跨层/头平均 → top 块）。KVArchive::blocks() 已给出 {allocation, begin_token, pages}，
ecall_pages(first, count) 已能按绝对 token 取页，接口够用。

## 10. W4 检索选块：四次实验，负结果（2026-11-06 夜）

### 做了什么

新建 `program/storage/kv_retrieval.h` / `.cu`（namespace `ninfer::models::qwen3_5::detail`，class `KVRetrieval`），
env `NINFER_KV_RETRIEVE=1` 门控，**默认关闭**。流程：prefill 期间在每层 `attn_mix` 里采集 K，按 64 token
一页求均值存进 ring（`kRetrievalRingPages=512` 槽，`kPageElems=1024`、`kPageStride=16384`），
归档时 `cudaMalloc` 一份每页均值挂到 `KVArchive::Block::means`（`kRetrievalPageMeanBytes`），
prefill 结束后 `freeze_query()` 冻住最后一个 query token，`rank()` 用 16 层点积均值打分，
`recall_into_tail()` 取 top-N 页从 archive 换入 `[sink_pages, sink_pages+n)` 槽位。

### 四个真 bug（都已修，教训留着）

1. **kernel 收到主机指针** → `hipErrorLaunchFailure`。`begin_chunk` 把 `std::vector<int32_t>` 的 `.data()`
   直接传给 kernel 解引用。改成 `cudaMalloc` + `cudaMemcpyAsync` 到 `chunk_positions_device_`。
2. **copy_page_means 堆溢出**（`0xC0000374`）。`std::vector<bf16> staging(page_count*kPageStride)` 只有 2 B/元素，
   却用 `cudaMemcpy(..., kPageStride*sizeof(float))` 拷入。改成先落 `std::vector<float> sums` 再转 bf16。
3. **环形槽碰撞**。`kRetrievalRingPages` 一度降到 128，但单个 chunk 最多跨 **320 页**（20480/64），
   槽被复用后 `tags_[slot] != page` 使该页被跳过，均值全零 ⇒ 分数全部相同、
   softmax 均匀到**恰好 `1/候选数 = 1/1311 = 0.000763`**。**分数精确等于 1/N 就是"全零/全等"的指纹。**
   槽数必须 ≥ 单 chunk 最大跨页数，保持 512。
4. **召回触发时机错**（最隐蔽）。原条件在 prefill 第一次滑移后的首个不跨页 chunk（base=3072）就触发，
   此时还没有最终问题；更糟的是一旦 `g_kv_recall_armed=true`，`skip_pages=min(64, drop_pages)`，
   而 prefill 后续 drop 只有 16 页 ⇒ `first_page == final_page` ⇒ **归档彻底停止**（只剩 112 页）。
   现在改成 `prompt_complete()` 门控，`[kv-recall] trigger fired` 只在 prefill 结束后出现一次。

### 结果：选块不达标（负结果）

```
[kv-layer] top page per layer: 0:760 1:760 ... 15:760
[kv-rank] blocks=77 pages=1311 candidates=1311 top: 760@0.579657 1272@0.006481 ...
[kv-rank] selected 64 pages range [51,1278] needle_hits=0
[kv-rank] needle zone best: #322 769@0.000547 ...
```

needle 区（页 768–800，由 W3-b 二分硬证：`64@45056` 和 `64@43048` 失败、`64@47104` 和 `64@49152` 成功）
在 top-64 里命中 **0**，最好名次 #322。四轮独立实验全部没有改变这个结论：

| 实验 | 改动 | 结果 |
|---|---|---|
| 层聚合 | 逐层 z-score 后平均 | 16 层**都**把 760 排第一 |
| query 取法 | 末 token / 末 32 token / 全 prompt | 排名几乎一致 |
| 候选均值中心化 | 减去候选集均值再点积 | 与归一化版**逐位相同** |
| 摘要粒度 | 64 token 均值 → 4 个 16 token 子块取 max | #309 → #322，等于没变 |
| RoPE 相位 | 采集点从 `text_rope` **之前**挪到**之后**（缓存里真实存的旋转后 K），query 也只取最后一个 token | top-5 顺序完全不变 |

### 判断

页级均值打分衡量的是"token 身份方向有多接近"，不是"内容相关性"。把采集点移到 RoPE 之后（数学上
`q_rot·mean(R(p)k) = mean` 真实注意力 logit 平均）**顺序仍然完全不变**，说明注意力相似度本身就不指向
needle。一个合理推测：这个模型是混合架构（GDN + 16 层全注意力），长距离查找可能发生在 GDN 状态里，
那 16 层全注意力并不承担检索职责。

**召回机制本身是好的**（W3-b 手工指定窗口能答对，与参考答案逐 token 相同），坏的只是自动选块的打分函数。

### 下一步（建议，未实现）

1. **最可靠**：在 attention kernel 里按页累加真实 softmax 权重（最后一层、最后一个 query token），
   用"这页被问题看了多少"直接当分数。不受 RoPE 影响，代价是给 kernel 加一路按页归约输出。
2. 如果注意力质量也不行（支持上面的混合架构推测），检索需要换思路：不要靠 Q·K，改用
   **每页存储 token 的文本指纹**（例如复用 sink 侧的小型分类器），或干脆把 W4 定为"手工区间 + 外部索引"。
3. 现阶段这批代码**默认关闭**，四格 GATE 不受影响；`NINFER_KV_RETRIEVE=1` 打开才启用。

### 复现

```
set NINFER_RESIDENT_TOKENS=20480
set NINFER_SINK_TOKENS=2048
set NINFER_KV_ARCHIVE=1
set NINFER_KV_ARCHIVE_MIB=4096
set NINFER_KV_RETRIEVE=1
set NINFER_KV_RECALL_PAGES=64
set NINFER_KV_RETRIEVE_TRACE=1
set NINFER_WINDOW_TRACE=1
python probe_rebuilt\run_capture.py build\infer_mini_nordc.exe <model> --tasks tasks_needle_mid_q.txt --ctx 262144 --max-new 16 --kv rk4v4-e8
```

### 10.1 续：选块已经找对了，真正的问题是**召回时机**

按 (层, kv head) 分开打分（64 个单元各自 z-score 后取最大），不再把 16 层 4 头平均成一团：

```
[kv-unit] top page per (layer,head): 0:760 1:760 ... (64 个单元全部指向 760)
[kv-rank] selected 64 pages range [327,1278] needle_hits=1
[kv-rank] needle zone best: #35 773 #69 771 #96 769     # 之前是 #322
```

needle 区从 #322 提到 **#35**，峰值页 760 距离答案所在区间（768–800）只差 8 页。改成
"以峰值为中心取一段连续页"、再回退 `NINFER_KV_RECALL_BACKOFF` 页之后，`[kv-recall]` 打出的
源 token 与 W3-b 手工成功的那次**完全一致**：`112 pages from token 45056`。

**但答案是错的**（`99143 ... 95761 443 669 24312 ...`），而同一份页、同一份二进制，只要把
`NINFER_KV_RETRIEVE` 关掉、改用 `NINFER_KV_RECALL_TOKEN=45056`，答案就**逐 token 正确**
（`45 669 24312 10846 8006 5434 12 19 19 22 16 248046`）。这就是一次干净的对照实验：

| 配置 | 召回页 | 召回时机 | 结果 |
|---|---|---|---|
| 手填 token（`NINFER_KV_RETRIEVE` 关） | 45056 起 112 页 | **第一次滑移时**（prefill 期间） | 正确 |
| 自动选块（`NINFER_KV_RETRIEVE=1`） | 45056 起 112 页 | **prefill 结束后** | 错误 |

**结论：选块已经选对了，错的是时机。** prefill 结束后才把页塞进窗口，最后一个 chunk 的注意力
（也就是"看到问题"的那一次）已经算完了，召回的内容只来得及参与 decode。输出里那段
`669 24312 10846 8006 5434 12 19 19` 正好是正确答案的中段，说明召回页确实被 decode 看到了，
只是慢了一步。

### 下一步：召回后重放最后一个 chunk

要真正生效，需要在 prefill 结束、召回完成之后**把最后一个 chunk 再跑一遍**（`prefill_chunk`
对同一段 `full_ids` 的第二次调用即可；该 chunk 的 K/V 已经写过，重算只是让它带着召回页重新
参加一次注意力）。否则无论选块多准，问题那一次前向都看不到它。

### 10.2 通了：自动检索 → 召回 → **重放最后一个 chunk**

关键一步：召回发生在 `commit_sequence_kv()` 里，而那时**最后一个 chunk 的注意力已经算完了**。
修法是在 `prefill.cpp` 的 chunk 循环里，最后一块提交之后立刻**把这一块再跑一遍**
（`prefill_text_chunk` 同一个 base/length，`finalize_at_end=true`），这样召回页才真正被
"读问题的那一次前向"看到。实测重放只有 **4 个 token**（最后一个 chunk 本来就很短），代价可忽略。

守卫：`static thread_local bool in_recall_replay`，否则重放会递归（每个 chunk 都判定
`remaining == 0`，第一版就是这么炸的，日志里出现 `[kv-replay] replayed 1024 tokens from 0/1024/2048`）。
判定条件必须用 `staged.cursor == staged.prompt_tokens`，不能用 `remaining == 0`。

**结果（默认参数，无任何调参）：**

```
===IDS needlemid=== 45 669 24312 10846 8006 5434 12 19 19 22 16 248046   ← 与参考答案逐 token 相同
[kv-recall] 112 pages from token 45056 -> slots [32,144) (mapped 320)
[kv-replay] replayed 4 tokens from 98178
```

整条链路全自动：`NINFER_KV_RETRIEVE=1` 打开后，采集 → 打分 → 选块 → 换入 → 重放，
不需要 `NINFER_KV_RECALL_TOKEN` 手工指定。

### 默认值（已内置）

- `NINFER_KV_RECALL_PAGES` 缺省 **112** 页。
- 回退量缺省 **slots/2**，即召回窗口以峰值页为中心对称展开（峰值 760 → 起点 704 → token 45056）。
- 重放缺省开启，`NINFER_KV_REPLAY=0` 可关。

### 仍需注意

- 重放的代价 = 最后一个 chunk 的 prefill，chunk 越大越贵（本例 4 token ≈ 0）。
- 检索默认仍然**关闭**（要显式 `NINFER_KV_RETRIEVE=1`），四格 GATE 走的还是老路径。

## 11. W5 完成：窗口与检索参数上了命令行

`milestones/20260928_decode26_prefill431/probe/mini_main.cpp` 里新增四条参数，直接用 `_putenv_s`
写回环境变量（下游读取点一行没改，风险最低）：

| 参数 | 环境变量 |
|---|---|
| `--resident-tokens N` | `NINFER_RESIDENT_TOKENS` |
| `--sink-tokens N` | `NINFER_SINK_TOKENS` |
| `--archive-mib N` | `NINFER_KV_ARCHIVE_MIB`（同时置 `NINFER_KV_ARCHIVE=1`） |
| `--kv-retrieval 1` | `NINFER_KV_RETRIEVE` |

改完要重编这个 TU：`python probe_rebuilt\compile_abs.py "<abs path>\mini_main.cpp" mini_main.obj`，
再 `python build\_mklib3.py` + `$env:NINFER_NORDC="1"; python probe_rebuilt\link_exe.py`。
（只跑 `_mklib3.py` 不会重编 extras，lib 字节数不变就是没编。）

验收（全部走参数，环境变量一个不设）：

```
--resident-tokens 20480 --sink-tokens 2048 --archive-mib 4096 --kv-retrieval 1
===IDS needlemid=== 45 669 24312 10846 8006 5434 12 19 19 22 16 248046
[kv-replay] replayed 4 tokens from 98178
```

## 12. 多用例验收：召回不只是单例走运

用例：96k 语料（`tasks_fw96k.txt` 的正文），needle 埋在不同深度、各有不同口令，逐题单独提问。
开关只差一个 `--kv-retrieval 1`，其余参数完全相同
（`--ctx 262144 --max-new 16 --kv rk4v4-e8 --resident-tokens 20480 --sink-tokens 2048 --archive-mib 4096`）。

| 用例 | needle 深度 | 检索关 | 检索开 |
|---|---|---|---|
| `needle_q25` | 25% | miss | **HIT** |
| `needle_q50` | 50% | miss | **HIT** |
| `needle_q75` | 75% | miss | **HIT** |
| `needle_q92` | 92%（仍在常驻窗口内） | HIT | HIT（ID 串逐 token 相同） |

前三个用例的 needle 都已被滑出窗口，关闭检索时模型答错；打开检索后全部答对。
第四个用例 needle 本来就在窗口里，检索开关不影响结果——**没有回归**。

复现：`python build\_multicase.py`（生成四个 `tasks_needle_q*.txt` 并跑八次），
结果落在 `build\_multicase.txt`。

一个坑：`releases\ninfer-hip-0.1.0-pre-r8\bin\ninfer_mini_nordc.exe` 单独启动会 0xC0000135
（找不到 DLL，依赖 ROCm 运行库在 PATH 上）；验证时用的是 `build\infer_mini_nordc.exe`，
两者 SHA256 相同（`5433232E…3C3B2B`）。发布包要独立可用，得把依赖 DLL 一并放进 `bin/`。
