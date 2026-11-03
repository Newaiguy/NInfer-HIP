# NInfer 原项目架构深度分析报告（iamwavecut / 沈三殊）

> 分析对象：`S:\NLP_Qwen\iamwavecut-ninfer-all`（iamwavecut 主分支，含三元 t2_g128_fp16 支持）
> 对照：`S:\NLP_Qwen\shensanshu-ninfer-kvmem`（沈三殊 KVMem 分支，34 文件改动）、`D:\ninfer-hip-migrate\shensanshu\ambolio-base`（base 副本）、我们的 HIP 移植 `D:\ninfer-hip-migrate\ninfer`
> 目标硬件背景：RTX 5090/4090/3090（原设计）→ gfx1201（AMD RDNA4，我们的移植目标）
> 证据格式：`相对路径:行号`；未注明可信度处为直接代码证据，标注【推断】处为综合推断。

---

## 0. TL;DR（一分钟结论）

1. **调度**：decode **不是**每 token 逐层 launch，而是启动期把整个 round（H2D ingress → 全模型前向 → 采样 → D2H egress）捕获进 **CUDA Graph**，运行期按 batch/frontier/verify-window 选图族、`cudaGraphExecUpdate` 换装、整图 `cudaGraphLaunch` 重放，CPU 每 round `device.synchronize()` 一次（`src/core/decode_graph.cpp:59-145`、`src/models/qwen3_5/program/graph_execution.h:11-22`、`decode.cpp:436-493`）。
2. **快**的核心：27B 三元权重 = **2.125 bit/weight ≈ 7.17 GB/token**，decode 每步只需读 7.17 GB 权重即可全模型前向；配合「每行一个 warp、静态所有权、40~136 个独立组加载在飞行」的 GEMV / 或 small-T s8/bf16 tensor-core 内核，实测只用到 DRAM 峰值的 68~77%：无投机 94/108/170 t/s（3090/4090/5090，`docs/performance/reference-2026-09.md:41-44,19-22,30-33`）；投机解码（MTP3 / DFlash2-5）把每轮权重读一次摊到 4~8 个 token，冲到 203~408 t/s（同文档 :59-60）。**"170-270 t/s" = 无投机 94~170（按卡）与投机 200~408 的并集**。
3. **KV 量化家族**：主路径 Paged KV（64 token/页），KV code+scale 双平面；9 种格式每 token/KV-head 从 bf16 1024B 一路压到 rk2v4-e8 216B；int8 家族 QK 走原生 **m16n8k32.s8 tensor core**（旋转域内积，反旋转被"Q 也旋转"隐式消掉）；4070Ti(672GB/s) 的 180~210 t/s 是**投机摊销**下的结果，权重+KV 两步带宽正好吻合。
4. **对 AMD gfx1201 的启示**：bf16/f16 的 FlashAttention-2 骨架、tiling、online softmax、paged-KV 遍历**可直接搬到 16x16x16 WMMA**（我们的 prompt_bf16_wmma/decode_t1_wmma 已验证）；但 **int8 s8 tensor-core（m16n8k32）在 gfx12 无对应硬件**，我们的 `mma_s8` 是软件 shuffle 模拟（~0.95 TFLOPS 上限），int8-KV 的 QK 只能"反量化加宽到 bf16 喂 WMMA"或保持模拟。

---

## 1. 源码地图（关键文件索引）

| 主题 | 文件 | 作用 |
|---|---|---|
| CUDA Graph 抽象 | `src/core/decode_graph.{h,cpp}` | Definition(capture)/Executable(instantiate/update/upload/launch) |
| 图执行/回退 | `src/models/qwen3_5/program/graph_execution.h` | `run_prepared`（图重放 vs eager）、`capture_graph` |
| decode round | `src/models/qwen3_5/program/decode.cpp` | ordinary / MTP / DFlash 三种 round，profile 选择与换装 |
| 图族构建 | `src/models/qwen3_5/program/graphs.cpp` | 启动期逐 profile 捕获全部图（ordinary/mtp/ngram/dflash） |
| round 缓冲 | `src/models/qwen3_5/program/round_buffers.h` | ingress/egress 固定布局、K≤15/63 窗口常量 |
| 三元权重 GEMV | `src/ops/linear/t2/t2_rowsplit_{storage,gemv}.cuh` | 2bit codec + 每行一 warp 静态所有权 GEMV |
| 三元 small-T | `src/ops/linear/t2/t2_small_t_{v2,i8}.cuh`、`t2_small_t_mma.cuh` | T=1..192 tensor-core 线性（decode/verify/short prefill） |
| 三元 prefill | `src/ops/linear/t2/t2_prefill_i8.cuh` | 128×64 s8 MMA 大 GEMM（3500+ t/s 来源） |
| KV codec | `src/ops/kv_cache/{int8_g64_codec,e8_root_codec,hadamard_d256,plane_types,d256_profile}.cuh` | G64/Lloyd/E8 根/旋转/格式规格 |
| KV append | `src/ops/kv_cache/append/{kernel,launch,geometry,k8v4_kernel}.cu(h)` | 旋转→量化→写页 |
| KV 管理 | `src/core/{paged_kv_cache,cyclic_kv_cache,evictable_kv_pool,linear_attention_state}.*` | 页表/环/GDN 状态池/VMM 租借 |
| decode attention | `src/ops/softmax_attention/dense/causal_cache/{small_t_i8,small_t_k8v4,small_t_nvfp4,small_t.cuh}` | split-KV 小 T（≤48 行）内核 |
| prefill attention | `.../causal_cache/{prompt_bf16,prompt_i8,prompt_i8_fast,prompt_fp8,prompt_nvfp4,prompt_common}.cuh` | Br=Bc=64 FA-2 风格 |
| MTP/投机 | `src/models/qwen3_5/program/speculative/{mtp.cpp,mtp_adaptive.h,target_verification.cpp}` | 1 层草稿、自适应宽度、整批验证 |
| DFlash/DFlash2 | `src/models/qwen3_5/load/{dflash,dflash2}.cpp`、`execution/draft.cpp` | masked-draft 模型加载与 round body |
| 转换器 | `tools/convert/{ternary.py,sources/gguf.py,methods.py}`、`tools/artifact/codecs/row_split.py` | PQ2_0 GGUF → t2_g128_fp16 无损重打包（码表重排） |
| 旋转融合 | `src/ops/kernel/hadamard_producers.cuh`、`src/models/qwen3_5/execution/rotation.h` | 1024 块 FWHT×±1 符号融合进 rmsnorm/gate/swiglu 生产者 |
| 权重布局 | `src/core/weight_view.cpp`、`src/artifact/permute_row_split.cu`、`src/core/weight.h` | RowSplit 几何/设备面板 |
| 性能文档 | `docs/performance/reference-2026-09.md`、`docs/gguf.md`、`docs/performance/bonsai2-27b-rtx5060ti-rtx4090.md`、`RELEASE_NOTES_*`、`README.md` | 5090/4090/3090 实测吞吐 |

---

# A. 引擎总架构

## A1. 算子调度架构：启动期 CUDA Graph 捕获 + 运行期整 round 重放

**结论**：decode 主循环是"一个 round = 一张已捕获的 CUDA Graph"。图在**启动/加载阶段**按 profile 一次性捕获完成；运行期按 (batch_size, execution_frontier 区间, verify_window) 选 profile，用 `cudaGraphExecUpdate` 把另一份 definition 换装进同一 executable，然后整图 `cudaGraphLaunch`；CPU 每 round `device.synchronize()` 一次做决策与提交。**不存在"每 token 逐层 launch"，也不存在运行期图内分支**——动态行为靠选图/换装 + 图内 host 节点 + device 端 overlay 实现。

证据链：
- 图抽象：`src/core/decode_graph.h:9-47` 与 `decode_graph.cpp:59-81`——`capture()` 用 `cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal)` 执行 body 后 `cudaStreamEndCapture`；`Executable::instantiate/update/upload/launch`（decode_graph.cpp:103-145）分别对应 `cudaGraphInstantiate / cudaGraphExecUpdate / cudaGraphUpload / cudaGraphLaunch`。
- round body（图内捕获的内容）：`decode.cpp:28-69` `ordinary_batch_body` = H2D 拷 `OrdinaryDecodeIngress`（定长结构体，`[kMaximumConcurrency=8]`）→ `card.ordinary_decode_batch(...)`（**整批 B token 一次模型前向**）→ `scatter(hidden→continuation_hidden_store)` → `ops::sample(...)`（**采样也在图内**）→ D2H 拷 egress。即"数据搬运+全模型+采样"都在图里，host 只读写固定结构体。
- 图执行 vs 回退：`graph_execution.h:11-22` `run_prepared`——executable 非空→`launch(stream)`，否则 eager `body()`；eager 只在 `use_cuda_graph=false`（`--no-cuda-graph`）时走（decode.cpp:443-448）。
- round 组织：`decode.cpp:400-534`（ordinary）：校验 lanes/budgets/frontier → `select_graph_profile(ordinary_graphs, batch_size, maximum_frontier,...)`（decode.cpp:103-116，按 batch×frontier 区间精确匹配；找不到抛 "CUDA Graph coverage is incomplete"，**无静默降级**）→ `install_graph_profile`（decode.cpp:130-138：`executable.update(profile.definition)` 换装）→ 填 `ordinary_host_ingress`（token/cache_pos/rope_pos/kv_table_row/state_slots/sampling，decode.cpp:451-470）→ `execution::ordinary_decode_batch(...)`（decode.cpp:484）→ **`device.synchronize()`**（decode.cpp:491）→ 读 egress 更新 ledger/prefix_identity、置 PendingCandidate（decode.cpp:496-517）。
- 图族规模：`graphs.cpp`——ordinary 按 batch 1..C × frontier 区间捕获（graphs.cpp:337-369）；MTP 再 ×verify_window×batch（graphs.cpp:372-429，`kMtpClassesPerWidth=64`）；DFlash 按 batch×窗口（graphs.cpp:476-538）；`instantiate_graph_family`（graphs.cpp:540-555）instantiate→upload→launch 预热→换 profile 再 upload。捕获前为每并发行预留 StateImage / 每 KV 保留一行 capture KV / 按代表 frontier 填 ingress（graphs.cpp:105-163、193-314），捕获后全部释放（graphs.cpp:569-591）。
- 三种 decode 后端：`decode_ordinary_batch`（无投机）、`decode_mtp_batch`（MTP 草稿，decode.cpp:536-777）、`decode_dflash_batch`（DFlash 草稿，decode.cpp:779+），由 `SpeculativeBackend` 选一；MTP/DFlash 圆在 copy round 时切换 `ngram_graphs` 图族（decode.cpp:614、872）。
- 多请求批处理：ingress/egress 是 `[kMaximumConcurrency]`（`include/ninfer/types.h:22` kMaximumConcurrency=8）定长数组，一轮只拷固定结构体一次，模型 batch=B 前向（decode.cpp:47-58）。

## A2. t2_g128_fp16 三元权重：加载/解码全链路

**结论**：格式 = 每 128 个权重 1 个 fp16 scale（2 bit code + 16/128 bit scale = **2.125 bit/weight**）；**无残差/epsilon 平面、无 high plane**（`weight_view.cpp:119-133` `high_bytes_per_row=0`，与 Q4/Q5/Q6 的本质区别）。GGUF PQ2_0 块格式与 NInfer 的 T2G128_F16S 布局**块级同构**，转换器做**无损重打包**（纯位映射，不改值、不重训）。权重侧的 Hadamard 旋转是 llama.cpp 三元量化用的 **1024 块 Sylvester-Walsh-Hadamard（FWHT）× ±1 符号向量**，**融合进激活生产者**（rmsnorm/gate/swiglu），权重码按旋转基存储；token 表以逆旋转存储、gather 时恢复。

证据链：
- 布局与解码原子：`src/ops/linear/t2/t2_rowsplit_storage.cuh:3-6` "2-bit two's-complement codes, four per byte, 128 codes and 32 code bytes per group, one binary16 scale per group"；`:15-21` `kGroupK=128/kCodeBytesPerGroup=32/kScaleBytesPerGroup=2/kCodesPerByte=4`；`:23-61` `T2DecodeAtom`——`decode_sixteen` 把 16 个 2bit code 按位域展开成 16 个带符号浮点（每 4 code 一个 scale 乘法）；`decode_quad` 把 1 字节 4 code 直接映射成 bf16 位模式 `{+1=0x3F80, -1=0xBF80, 0=0}`——**code 本身零乘法**。码值两补码 00=0/01=+1/11=-1，**10(-2) 在工件语言之外**（:5-6）。
- GGUF 导入：`tools/convert/sources/gguf.py:9-13,61,318-334`——PQ2_0(type 142) 块 = 128 权重 + 34B（2B fp16 `d` + 32B 码）；GGUF 码表 00=-1/01=0/10=+1（11 非三元，导入拒绝）。`tools/convert/ternary.py:250-271,410`：`read_ternary→decode_pq2_0` 得到 {-1,0,+1} → `EncodedRows(T2)` → `method=import_encoded`（`methods.py:302-380` "Preserve codes, scales"）→ `tools/artifact/codecs/row_split.py:65-74,109-144` `_pack_two_bit` 重打包为两补码 {11,00,01}——**值完全不变**（README.md:132-135 "without rounding"），是码表重排而非重量化。
- RowSplit 布局：`src/core/weight_view.cpp:79-179,296-327`——按行(row-major over K)分片，每行 128 一组（`group_size=128, code_bytes_per_row=groups*32, scale_bytes_per_row=groups*2`，K 对齐 128）；每 (行,128-K 组) 一个独立 fp16 scale，无 bias；`src/artifact/permute_row_split.cu:12-93` `RowSplitPanel` 设备面板：4 行 ×32B 码记录拼成整 128B 行供 prefill 流式读取（.ninfer 文件不明示，上载后原位置换）；`t2_weight_view.h:15-30` 行切片即指针算术。
- 旋转融合（激活侧）：`src/models/qwen3_5/execution/rotation.h:19-22`——"W·diag(s)·H per 1024-block；残差流保持 primal 基，只有旋转投影的输入被变换"；符号向量来自 GGUF `prism.hadamard.sign_values`（宽度 5120/6144/17408，`ternary.py:54-55,167-177`）；融合点 = `rmsnorm_hadamard_5120_kernel` / `silu_mul_hadamard_quarter_kernel` / `gated_rmsnorm_hadamard_d128_kernel`（`src/ops/kernel/hadamard_producers.cuh:31-93,188-305`，`text.cpp:894,1130,1150`）；未融合处走 `rotated_input → hadamard_transform`（rotation.h:35-42）。token 表逆旋转存储，`embed_gather_t2_hadamard_kernel`（hadamard_producers.cuh:253-305）gather 后恢复（`out = 2^-5·signs·H^T·(code*scale)`，2^-5=1/32 为 FWHT 归一化，`ternary.py:74`）。
- 运行时 route：`src/ops/linear/t2/t2_dispatch.cpp:11-31,33-68`——按 (n,k,t) 选内核（详见 B1）。

## A3. KV cache 架构：Paged 主路径

**结论**：主推理路径是 **Paged KV**（页大小 64 token/页，页内 token-major，block_table 解析物理页）；并存三种非 paged 形态（cyclic ring 仅 DFlash 局部 draft 层、GDN linear-attention recurrent 状态池、VMM 粒度 EvictableKVPool 租借）。所有量化格式共享同一套 **code plane + scale plane** 平面化存储，由 `PagedKVStorageLayout`/`D256KVCacheProfile` 单一规格表驱动。

证据链（详见 C 节）：
- 页寻址：`src/ops/kernel/paged_kv_address.cuh:9` `kPagedKVPageShift=6`（64 token/页）；页内 layout：`src/core/paged_kv_cache.cpp:103-107` 平面形状 `[leading_extent, 64, kv_head, physical_page]`（token-major、leading 最快维、page 最外层）。
- 每 token/KV head 字节数（K+V，含 scale，head_dim=256）：bf16 **1024** / int8_g64 **528** / fp8-row256 **516** / rk8v4 **408** / k8v4 **402** / rk4v4 与 rk4v4-e8 **280** / nvfp4 **288** / rk2v4-e8 **216**（`paged_kv_storage.h:66-118`、`d256_profile.h:43-129`、`docs/maintainer/paged-kv-cache.md:273-281` 三方一致）。
- append 路径（`append/kernel.cuh:190-254`）：读 BF16 K/V → K 做 D256 归一化 Sylvester Hadamard 旋转 → 按 G64 组 absmax 求 fp16 scale → 量化写 code 平面；V 在 int8 家族不旋转。decode 读取：split 内核把 block_table staged 进 shared（≤64 页，`small_t_i8.cuh:228-239`）。

## A4. MTP 投机解码

**结论**：MTP 是**共享主干的 1 层草稿模块**（`mtp/layers/0/` 单 full-attention 层 + 共享 token_embedding/output_head），逐 token 自回归生成草稿；每轮把 draft 与 anchor 拼成 `[K+1, B]` 整批做**目标模型验证**（一次前向验证 K 个草稿 + 1），提交 accepted+1 个 token；K=`--draft-tokens` ∈[1,15]（默认 3），adaptive 模式运行时在 min(3,K)..K 间换宽度。

证据链：
- 草稿形态：`src/models/qwen3_5/load/mtp.cpp:5-16`——`input_projection{h,2h}`、embedding_norm/hidden_norm/final_norm、`layer=bind_block(...,"mtp/layers/0/",FullAttention)`（**只有一层**）、`token_embedding=target.token_embedding`、`output_head=target.output_head`（共享）。
- 验证机制：`src/models/qwen3_5/program/speculative/mtp.cpp:128-158` `speculative_prepare_verify_inputs` 构造 `verify_ids[K+1,B]`（anchor 打头，j 列=drafts[j-1]）→ `target_verification.cpp:8-45` `target_verify_accept`：`card.target_verify_batch` 对 K+1 列整批目标前向 + 接受采样（贪婪前缀匹配，命中失败时以残差分布采样）。
- round 出几个 token：`decode.cpp:702-712`——egress `licensed_counts[row]=accepted_drafts+1`；`BatchedGeneratedRound` 带 row_counts/row_stride=width（decode.cpp:758-765）。
- 自适应宽度：`speculative/mtp_adaptive.h`（全文）——`MtpAdaptiveSignal` 每位置快/慢 EMA + 存活率先验，`MtpAdaptiveBatchController::select`（:182-303）按"每单位成本预期提交 token"选宽度；宽度变更需候选连胜；capture 覆盖每个宽度一套图（graphs.cpp:372-429）。
- 实测接受率：`docs/performance/reference-2026-09.md:85,88`（5090，rk4v4/rk8v4，MTP3：接受率 0.36~0.57，每轮 2.06~2.71 token）；`docs/performance.md:63-64`（MTP3 56% 接受 / 58.3 tok/s，--lm-head-draft 62.9）。
- ngram copy 草稿并存：`decode.cpp:590-602`——有 ngram 匹配行的 round 变 copy round，走 `ngram_graphs` 图族，默认 15 个拷贝 token。

## A5. DFlash2 与 proposal head

**结论**：DFlash2 是**独立 masked-draft 模型**（不共享主干：feature_projection 条件化 + 每层 attention/mlp 动态卷积 + candidate_selector 稀疏候选），以 target hidden feature 为条件、用 mask token 块并行草稿；proposal head（`--lm-head-draft`）是独立降秩线性头，与共享的 Full output_head 是"草稿分布来源"的二选一关系，**验证始终由 target 全词表 logits 决定**。

证据链：
- 加载：`src/models/qwen3_5/load/dflash.cpp:5-45`——feature_projection（从 target 的 target_layer_ids 层取特征）、context_norm/final_norm、token_embedding/output_head **复用 target**（:18-19）、每层 attention 含 context_key/context_value 条件注意力；`load/dflash2.cpp:9-40`——每层 `attention_conv`/`mlp_conv` 动态卷积（base_kernel{2,k,h} + kernel_projection{rows,h}）、selector = hidden_projection + predecessor/successor_codebook。
- 图中注入：`execution/draft.cpp:571-718` `dflash_decode_batch_body` 整段被 `capture_dflash_decode_batch` 捕获（:742-748）；图内顺序：append_context → propose（dflash2 masked-block 前向 + linear_topk 候选 + selector 生成稀疏 proposal_q，draft.cpp:330-389）→ ngram overlay → structured host 节点 → verify。
- proposal head：`include/ninfer/types.h:103-106` `ProposalHead{Full,Optimized}`；Optimized 加载独立 `proposal/head{rows,h}`（`load/text.cpp:188-208`）+ argmax 后 remap（`execution/text.cpp:605-622`）——降秩/裁剪词表头，只负责草稿打分。

---

# B. 性能关键设计（重点：原项目为什么快）

## B1. decode GEMV：两条路线（SIMT GEMV 与 small-T tensor-core）

**结论**：decode 的线性层有两条实现，按 (n,k,T) 路由（`t2_dispatch.cpp:11-31`）：
1. **small-T tensor-core 内核（默认，T=1..16）**：`t2_small_t_v2.cuh`（bf16 A16）与 `t2_small_t_i8.cuh`（s8 激活 i8 路线），权重流达 **430~660 GB/s**（RTX 3090 实测，t2_dispatch.cpp:15 注释）。
2. **SIMT rowsplit GEMV（对照/备选，`NINFER_T2_DECODE=simt`）**：`t2_rowsplit_gemv.cuh`，权重流 260~430 GB/s（同注释）。

170~270 t/s 的来源是**权重字节数**与这两类内核的带宽利用率的乘积：
- 27B 三元 ≈ **7.17 GB/token**（码 6.75 GB 占 94% + scale 0.42 GB）；单令牌权重流下限（100% 带宽）：3090(936GB/s)≈130、4090(1.01TB/s)≈140、5090(1.79TB/s)≈250 t/s。
- 实测无投机：3090 **94.1** / 4090 **108.4** / 5090 **170.5** t/s（reference-2026-09.md:41-44,19-22,30-33）→ 权重流 674/774/1220 GB/s = **DRAM 峰值 68~77%**——内核卡在 DRAM 带宽，剩余差距来自激活读、L2 竞争、行端片尾。
- 投机（MTP3/DFlash2-5）时每轮权重只读一次、产出 4~8 个 token：4090 MTP3 **203** / DFlash2-5 **244**、5090 MTP3 **329** / DFlash2 **366**（同文档:59-60；bonsai2-27b-rtx5060ti-rtx4090.md:131-145）。5090 DFlash2 366 t/s ≈ 每轮 ~5.6 token ≈ 实际权重流仅 ~717 GB/s。**"170-270 t/s" = 无投机 94~170 + 投机 200~400 的并集**。

### R8W1 SIMT GEMV 设计（重点，B5 相关）
`t2_rowsplit_gemv.cuh:34-88` 定义调度，`:75-85` 的核心注释（**原项目为何这样设计**）：
> "One row per CTA with eight warps (five groups each) ran at a third of the DRAM bandwidth: a warp's five dependent group iterations end long before enough bytes are in flight, so the kernel was bound by per-CTA latency, not by traffic. **A warp per row keeps 40..136 independent group loads in the unrolled loop and cuts the CTA count eightfold.**"

即：
- **每行一个 warp（R8W1）**：CTA 8 行×1 warp（8 warp=256 线程，grid=rows/8），warp 静态拥有整行的 K（40/48/136 组，对应 K=5120/6144/17408），每个 warp 的 unrolled 主循环里有 **40~136 个独立 16B 组加载在飞行**（MLP，memory-level parallelism）——这是从"每 CTA 一行 8 warp"（只有 5 个在飞行加载、被 per-CTA 延迟卡死，只有 1/3 带宽）改出来的。
- lane 映射 PackedByte4：`lane i` 拥有每组 32 字节里的字节 i（即 code 4i..4i+3）→ **每线程权重数 = 组数×4**（K=5120→160、6144→192、17408→544）；scale 由 owning lane 保存进寄存器槽（`kScaleSlots=⌈组数/32⌉`：40→2、48→2、136→5）、经 `__shfl_sync` 广播（t2_rowsplit_gemv.cuh:145-171）。K 是编译期事实（static ownership），无动态索引。
- 核函数：`t2_rowsplit_gemv_kernel`（:232-298）`__launch_bounds__(256,1)`（minBlocks=1）；共享 ≤48 KB code tile（静态断言 `kCtaWarps*kCodeVectorsPerTile*16 ≤ 48KB`，:71）；寄存器开销极小（2-5 个 scale 槽 + 1 累加）——**算力远非瓶颈**；`t2_gemv_byte_partial`（:97-109）每字节 4 code = 4 次 bit-select + 条件加/减；`warp_reduce_sum` 后 lane0 写 bf16 输出。
- `T2GemvR4W1WordSchedule`（:87-88）：词表/草稿头（K=131072/248320）用 PackedWord16 动态所有权、每组 8 词、每轮 4 组。
- **默认路线澄清**：T=1 默认走 small-T tensor-core（`launch_t2_small_t_v2`），SIMT GEMV 仅 `NINFER_T2_DECODE=simt` 时启用做 A/B（t2_dispatch.cpp:14-20,44）——SIMT GEMV 的价值是"证明纯带宽下 SIMT 手写足够"，以及作为低占用对照。

### small-T（T=1..192）tensor-core 设计
`t2_small_t_v2.cuh`（bf16 A16，T=1..16 默认 decode 路线）与 `t2_small_t_i8.cuh`（s8 激活路线，README 说 decode/verify/short-prefill ≤192 token 用它）：
- **v2（A16）**：8 warp/CTA，`KWarps`(4 或 8) 个 warp 分 64-k slab，CTA 覆盖 16/32/64 行；码+scale 由 cp.async 双级流水；A 片段用 `__byte_perm` 双字节表（0/+s/-s 的 bf16 位模式 0x0000/0x3F80/0xBF80）从码字解出，B 片段 ldmatrix；`mma.sync.m16n8k16`；调度表 `t2_small_t_v2.cu:88-103`（T≤4→R16；T=5..8 宽输出→R32K8，gate_up 601 vs 551 GB/s；heads→R64，713 GB/s）→ decode 用 ~430~660 GB/s 权重流（t2_dispatch.cpp:14-15 注释）。
- **i8（A8Int）**：激活量化成 s8 + **每 (token, 64-k 组) 一个 fp16 scale**（`kT2I8ActivationK=64`，s8 码 [T,K] token-major、scale [K/64,192] group-major，两个输出列共用一次 32-bit scale 加载，`:12-16,344-377`）；量化 = 组内 8-lane amax 归约、scale=amax/127、码钳 [-127,127]（不用 -128）。
- **解码 = 4 次 `__byte_perm`（PRMT）解 16 个权重**：`kT2I8Lut=0xFFFE0100`（{0,+1,-2,-1} 字节表）+ selector nibbles（t2_small_t_i8.cuh:96-100, 71-79）；对比 bf16 路线"每 16 权重 16 次展开"，i8 路线算术减到 1/4，TensorCore 时间也减到约 1/4。
- 流水线：codes/scales 由 `cp_async<16,Cache::cg>` 多级（kStages≤4）staged 进 shared；激活直接从 global 经 L1 读（`:10-13`）。
- m16n8k32 的 k 槽位 A/B 同 permutation：A 侧用 even/odd code mask 查表、B 侧对激活字节做 byte-permute（`:18-22`）；int32 每组累加后按行×列 rescale 一次。

## B2. decode attention：split-KV 小-T + int8 QK（为什么 4070Ti 能 180-210 t/s）

**结论**：decode attention 是"1 CTA 管 1 个 KV head × ≤48 query 行"的 split-KV partial 内核（`small_t_i8.cuh`）；**带宽上 decode 每步要读全部历史 KV = 上下文 × 模型级每 token KV 字节**，quant 格式把这一项压 2~5 倍——这是低带宽卡的关键；4070Ti(672 GB/s) 的 180~210 t/s 是**投机摊销**后的结果（每轮权重+KV 只读一次、产出多 token）。

证据与核算：
- 内核组织：`small_t_i8.cuh:58-107`——`RowCount=TokenTile×GroupSize≤48`、`RowTiles=ceil(RowCount/16)`、`Bc=KeyBlock∈{32,64}`；grid=(KVHeads, splits, batch)（:141-143）；生产者 warp 算 QK+online softmax、其余 warp 做 V dequant/PV（:33-42）。
- Q/K 都量化：Q 也做 D256 旋转 + G64 量化（small_t_i8.cuh:341-373）；QK 用 `ldmatrix+s8 mma`（:712-740），每组乘 `qs[row,g]*ks[key,g]`（:743-748）——**旋转域内积 ≡ 原域内积**（H 正交），反旋转被"Q 也旋转"消掉，无需显式做（详见 C1）。
- 带宽核算（672 GB/s，180-210 t/s）：27B 的 16 FA 层 × 4 KV head → 模型级每 token = 格式字节×64。int8_g64=33.0 KiB/token：C=100K → 3.3 GB/步 → 672/3.3≈**204 t/s**（纯 KV 项）；rk4v4-e8=17.5 KiB/token：C=262K≈146 t/s。但**每轮还要读 7.2GB 权重**，纯 decode 在 672GB/s 下只有 ~64 t/s（C=100K）；180-210 必须靠 MTP/DFlash 每轮产多 token 摊销（4070Ti 上 DFlash2-5 ≈ 2.4~2.9 token/轮 → 每 token 有效带宽需求 ≈ (7.2+C×33KB)/tokens_per_round）。
- 实测佐证：文档 reference-2026-09.md:58（5090 rk4v4 131K=134.6 t/s）、:19（32K=157.8）、:85-88（DFlash2/MTP 每轮 2.2~3.1 token）。

## B3. prefill 内核：MMA 组织与 3500+ t/s

**结论**：prefill 分两部分——attention 走 FA-2 风格 bf16 m16n8k16（Br=Bc=64，4 warp，96 KiB 单缓冲 smem，cp.async 双阶段重叠，bottom-right causal）；三元线性走 **128×64 int8 MMA tile**（`t2_prefill_i8.cuh`，2 warp×2 warp，3 blocks/SM，~134-138 TOP/s 于 RTX 5060 Ti，超过 cuBLAS+转换）。

**"3500+ t/s" 溯源（重要）**：README 没有字面的 3500；最接近的官方实测是 **RTX 4090 上 Bonsai2-27B 预填充 9K token = 3305 t/s**（8K/32K/64K = 3305/2867/2375，`docs/performance/bonsai2-27b-rtx5060ti-rtx4090.md:248-257`）与 Qwen3.8 groupwise-int 在 3090 上 7.7K token = 3274.7±11.3 t/s（`qwen3.8-27b.md:56-61`）。TTFT 侧：5090 32K=5.2s→~6.3K、131K=30.2s→~4.3K（`reference-2026-09.md:71`）。核算：每 token 权重流 ≈2.7 GB（27B×2.125bit 中文本层主 GEMM 部分）→ 3305 t/s × 2.7GB ≈ 8.9 TB/s ≈ 4090 带宽的 ~80% 饱和；机制 = **大 tile 摊薄权重重读 + t2/int8 码流 4× 压缩 + 3 CTA/SM 占用隐藏延迟**（T=1024 时 streaming ≈ 67% 的 kernel 时间，`docs/performance.md:192-196`；tile 从 128×128 加宽到 64×512 提升 40%，:198-202）。11,822 t/s@4K 是 NVFP4 W4A4 Blackwell(120a) 专用路线，与 mma.sync 族无关。

证据链：
- attention：`prompt_bf16.cuh:6-16,64-84`——Br=64/Bc=64、4 warp 128 线程、每 warp 16 query 行、96 KiB 动态 smem 单缓冲、m16n8k16 bf16 MMA、exp2 online softmax、grid=(tokens/64, q_heads)；Q/K/V 走 swizzled smem + `cp_async<16,cg>` 重叠（:41-62）。
- 三元 GEMM：`t2_prefill_i8.cuh:37-62`——`kRows=64(=2×4×16)/kColumns=64(=2×4×8)/kStages=2/kMinBlocks=3`；`:4-15` 注释明确 "128 x 64 tiles with three blocks per SM won over 64 x 128 and 256 x 64"，且 int32 partial 跑整个 128-k 权重组、激活 scale 每 (token,128k)——用 **magic-number float 减法**（`0x4B400000`=1.5×2^23，:202-213）省掉 int→float 转换；解码 9 条指令/词（:17-21）。
- i8 激活量化：`t2_prefill_i8_quantize_kernel`（:238-292）——每 token 每 128-k 组 absmax/127，shuffle 成 permute16 顺序。

## B4. 三元解码指令效率：LUT / PRMT 展开，每权重约 1-2 条指令

**结论**：三元权重 code∈{−1,0,+1}（2bit 补码），**code 本身无需乘法**——GEMV 里每权重 = 1 次有符号加/减（0 乘法），组的 fp16 scale 每 128 权重乘一次；small-T i8 里每 16 权重 4 次 PRMT 查 `{0,+1,-1}` 字节表。对比 Q4（每权重乘）与 bf16（搬运即瓶颈），三元把"每权重字节的算术成本"降到极低，使 decode 成为**纯带宽问题**：整模型 decode = 27e9 次 add/token，3090@94 tok/s ≈ 2.5e12 add/s ≪ 35.6 TFLOP fp32 算力上限——指令吞吐永远不是瓶颈。

证据：
- `t2_rowsplit_gemv.cuh:14-15` 注释 "A weight of {-1, 0, +1} needs no multiply: the group partial adds or subtracts activations and the binary16 scale is applied once per group."
- `t2_rowsplit_storage.cuh:23-49` decode_quad 直接产出 bf16 位模式（+1=0x3F80/-1=0xBF80/0=0）；SIMT 展开 `field=(packed>>2j)&3`（位 0=量、位 1=号）。
- `t2_small_t_i8.cuh:96-100` `kT2I8Lut` PRMT 表 + 4 次 byte_perm/16 权重（even/odd 掩码 `&0x33333333` 即 PRMT 选择器）；`:4-8` 注释对比 bf16 的 "sixteen" vs i8 的 "four prmt"；prefill 版 "every code word decodes in nine instructions"，int32→float 用魔法数减法 `kMagicBits=0x4B400000`（1.5·2^23）省 cvt、整组 128-k 只乘一次 scale（t2_prefill_i8.cuh:17-21,202-213）。
- 带宽核算：每 token 权重字节 = 27e9×2.125/8 ≈ **7.17 GB**；实测 3090/4090/5090 无投机 94/108/170 t/s ⇒ 权重流 674/774/1220 GB/s（**DRAM 峰值 68~77%**）。

## B5. "每 SM 一个 GEMV"式并行策略：有变体，但不是 persistent

**结论**：三元 GEMV 没有 literal 的"每 SM 一个 GEMV persistent kernel"，而是**"每 row 一个 warp + 静态所有权 + 深加载 ILP"**（R8W1，B1 详述；grid 按行切、每 CTA 8 行、行内 1 warp 独占整行、无 split-K，多 CTA 共置一个 SM）；真正的 cooperative/persistent 内核只出现在 GDN gating（`gdn_gating_proj/bf16/bf16_gdn_gating_proj_gemm_mma.cuh:11-20,350`，网格级 `this_grid().sync()` 做 split-K 归约）。small-T 侧是每 CTA 16/32/64 行 × 列 tile 的常规 GEMM tile（调度表 `t2_small_t_v2.cu:88-103`：T≤4→R16、宽输出→R32K8、heads→R64），prefill 侧靠 3 blocks/SM 的 occupancy 覆盖带宽。配套 `RowSplitPanel` 设备面板（4 行码记录拼整 128B 行，`permute_row_split.cu:12-93`）专为"多 CTA 同时流式行块"服务。

---

# C. KV 量化家族（int8_g64 / e8_root / small_t_i8 / rk4v4-e8）

## C1. int8_g64_codec.cuh：G64 scale 与旋转

**结论**：G64 = 64 个连续维度共享 1 个 fp16 scale；量化前先做 D256 归一化 Sylvester Hadamard 旋转（吸收 outlier、使各组 scale 均匀）；append 顺序 = 旋转→量化→写码；decode 时 Q 用同一旋转，QK 直接跑旋转域 s8 内积（正交性使内积不变），scale 以 `qs×ks` 乘入 int32 MMA 输出——**反旋转被"Q 也旋转"隐式消掉，不需要显式做**；只有 V 也旋转的 k8v4/nvfp4 家族才在 reduce 里显式反旋转。

证据：
- G64 常量：`kv_cache/int8_g64_codec.cuh:22-24` `kKVCacheInt8HeadDim=256/kKVCacheInt8Group=64/Groups=4`；scale=FP16-RNE(absmax/127)，反向用 represented scale 的倒数（:56-63）。
- 旋转矩阵：`kv_cache/hadamard_d256.cuh:43-65`——warp 级 5 阶段 Sylvester butterfly + 3 级 H8 组合，末尾乘 `0x1p-4f`（H256 归一化 1/16）；append 与 Q 侧同源。
- append：`append/kernel.cuh:194-254` 读 K → 旋转 → 4 个 G64 组循环 `warp_max(absmax)` → 量化写；V 不旋转。
- decode：`small_t_i8.cuh:743-748` `score += q_scale_r0[g] * ka * c0`；Q 侧旋转量化在 :345-373。V 反量化：int8_g64_codec.cuh:328-341（bf16 加载器）与 :370-383（f16 加载器），8 维乘同一 vs scale 打包进 bf16/f16x2 喂 PV MMA；:343-354 注释警告 f16/bf16 加载器串用会造成 3-11 倍精度损失（`plane_types.h` static_assert 堵死）。
- k8v4 反旋转：`small_t_k8v4.cuh:648-658` reduce 前对归一化输出再跑 `normalized_hadamard_d256_inplace`（H 对称，逆=自身）。

## C2. e8_root_codec.cuh：E8 lattice / 240 根表

**结论**：rk2v4-e8 把"每 8 个连续维度"编码成 2 字节：1 字节 = 240 个 E8 根（Z⁸ 根系统：±e_i±e_j 型 112 个 + ±1/2 全符号型 128 个）中最近根序号，1 字节 = 4-bit 对数半径 + 4-bit 残差轴。**它不取代 G64 scale**（scale 平面与 int8 一致），而是换掉"每维 4-bit 的幅度表达"——8 维共享方向根 + 共享半径，K 行仅 64B（rk4v4-e8 的 1/2、int8 的 1/4）。rk4v4-e8 则是**无根表的保守版**：每 8 维块吸附到 D8/D8+1/2 格点后存 int4，与 rk4v4 同字节数（280B），仅靠格点吸附降量化误差。

证据：
- 240 根表：`e8_root_codec.cuh:31-96`（uint64 存 8 个 int8 字节，根 r<112 为 ±e_i±e_j、r≥112 为偶负号 ±1/2 全符号）；半径量表 `kKVCacheE8RadiusScale[16]`=2^((k-8)/3)（:98-105）；编码 `kv_cache_e8_root_encode`（:214-307，warp 8 lanes/octet，算范数→相对半径查 14 阈值→pair 根/全符号 half 根 + 残差轴）；解码 `kv_cache_e8_root_decode_block`（:348-366）表驱动（RootLanes + Even/OddCodes + 一次 `__byte_perm`），无算术。
- rk4v4-e8 格点吸附：`int8_g64_codec.cuh:169-227` `kv_cache_e8_nearest`（D8 全取整奇偶校验 vs D8+1/2 减 0.5 再取整，取更近者；不保留 coset bit，:164-165 注释），读侧即普通 packed int4 解码。
- 消费端分发：`KvKeyCoding` 枚举选展开器（int8_g64_codec.cuh:389, 410-419），QK 路径不变。

## C3. small_t_i8.cuh：decode int8 内核设计（load_k_tile / expand16）

**结论**：1 CTA = 1 KV head × ≤48 query 行；Q 与 K 都量化（int8、G64），QK 走原生 m16n8k32.s8（K 直接以 int8 进 shared 不反量化）；V 单独反量化成 fp16 tile 走 FP16 PV MMA。`load_k_tile` 把下一 tile 的 packed key 预取进寄存器、跨 QK/PV 停留，tile barrier 前经 `expand16` 展开回 int8 写 shared；三种 expand16 分别服务 Lloyd4（LUT）、Int4E8（vsub4 解包）、RootE8（根表 4 字节还原 16 维）。w1~w8=TokenTile、h16/h24=Q-head 几何（16Q/2KV 与 24Q/4KV）。

证据：
- 组织：`small_t_i8.cuh:58-107,141-150`；实例化：`small_t_i8_w1_h16_append.cu:7` 等 14 个变体；`geometry.cuh:15-16`。
- load_k_tile / commit_k_tile：`small_t_i8.cuh:434-456,468-487`；expand16 三实现：Lloyd4 `int8_g64_codec.cuh:277-291`（两次 __byte_perm 查 `kKVCacheLloyd4PosLo/Hi/NegLo/NegHi`，值 {6,18,31,44,58,75,96,127}）、Int4E8 `:232-244`（`__vsub4` 双半字节解包 + __byte_perm 重排）、RootE8 `e8_root_codec.cuh:370-375`。
- QK scale 合入 :743-748；页表 staged 进 shared `physical_pages_s[64]`（:228-239）。

## C4. rk4v4-e8 vs bf16 / rk8v4：精度-速度权衡

**结论**：rk4v4-e8 在**不换内核、不换 QK 精度**的前提下把每 token/KV head 从 408B（rk8v4）压到 280B（-31%），quick-corpus PPL 5.631→5.650（+0.019），256K 窗口省 2.0 GiB（README.md:160-166）；rk2v4-e8 216B、PPL 5.820、decode 慢 4%（README.md:206-215）。k8v4 **不是** E8 家族成员，而是为 sm_86/89（无 FP8/FP4 tensor core）的降级适配：K 复用 fp8-row256、V 复用 nvfp4-G16，Q 不量化只旋转、QK 需先把 K 反量化到 BF16（`small_t_k8v4.cuh:3-15`）。

---

# D. 移植启示（对标 gfx1201 AMD）

## D1. 可直接搬到 AMD WMMA（bf16 加宽）的设计

AMD 侧（我们的移植）已通过"零 shuffle WMMA 重写"把原项目骨架搬到了 gfx12 `__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12` 上。**注意：原项目的 ldmatrix/swizzle/K 循环重叠结构本身没有搬**，而是换成了"Q/K 按 HW fragment 布局直读 global + V 转置 smem"的新组织。可搬/已搬：

| 原设计 | 原位置 | AMD 落地 |
|---|---|---|
| FA-2 prefill 骨架（grid=(q-tile,q-head)、Br=Bc=64、4 warp×16 行、online softmax、bottom-right causal、paged-KV 走） | `prompt_bf16.cuh:6-16,64-84,67-120` | ✅ `prompt_bf16_wmma.cuh:269-272,305-311`（gfx12 `__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12`，:56-71）；QK A/B fragment **直接从 global 零暂存零 shuffle 构造**（:14-18）、V 转置暂存 Vt[d][t]（:19-21） |
| T=1 decode split-KV partial 契约（grid/split/partial m/l/acc/reducer） | `small_t.cuh` / `small_t_tc_partial_bf16` | ✅ `decode_t1_wmma.cuh` 保持 split-KV 契约、换 WMMA 引擎；64-key block 仅 2 次 __syncthreads（:22-23） |
| XOR swizzle 家族（8-key 组） | `prompt_common.cuh:50-52` | ✅ `prompt_bf16_wmma.cuh:132-140`（d-major/token-major 各自 swizzle） |
| 分块 softmax 流程（行 max → alpha → P=exp2 → m/l 更新）与 P 一次 bf16 舍入 | `prompt_bf16.cuh:252-351,294-339` | ✅ `prompt_bf16_wmma.cuh:553-584` |
| scale 折进 exp2 + epilogue 单次 `__frcp_rn` | `prompt_bf16.cuh:187,398-403` | ✅ `prompt_bf16_wmma.cuh:349,618-619` |
| K/V 越界清零防 NaN 语义 | `prompt_bf16.cuh:55-59` | ✅ `prompt_bf16_wmma.cuh:211-222` |
| int8-KV Q 的 D256 Hadamard 旋转 + G64 量化流程 | `prompt_i8.cuh` / `small_t_i8.cuh:345-373` | ✅ `prompt_bf16_wmma.cuh:365-401,429-441`、`decode_t1_wmma.cuh:213-236,306-360` |
| 硬件原语映射 | ldmatrix.x4/.trans（mma.cuh:7-31）、mma.m16n8k16 | gfx12 不再需要 ldmatrix（HW 布局直读/LDS.128）；mma_bf16/f16 → `__builtin_amdgcn_wmma_f32_16x16x16_{bf16,f16}_w32_gfx12`；未用 rocWMMA/cooperative_groups，纯内建函数 |
| 三元 rowsplit GEMV（每行一 warp、静态所有权、深加载 ILP） | `t2_rowsplit_gemv.cuh:34-88` | ✅ `linear/ternary/ternary_rowsplit_gemv.cuh`（**指令集无关**，纯 FMA/shuffle） |
| 三元 small-T / prefill 的（PRMT 解码 / magic-bias rescale）算法 | `t2_small_t_i8.cuh:96-100`、`t2_prefill_i8.cuh:202-213` | ⚠️ 算法可搬，但 MMA 指令需换（见 D2） |

## D2. 依赖 NVIDIA 特性、需要 AMD 替代的清单

| NVIDIA 特性 | 用途 | AMD gfx1201 替代/降级 | 现状 |
|---|---|---|---|
| m16n8k32.s8 tensor core | int8-KV QK、三元 i8 线性、prefill i8 | **gfx12 无 int8 WMMA** → ①反量化加宽到 bf16/f16 喂 16x16x16 WMMA（DRAM 带宽仍省，smem/MMA 数翻倍）；②保持 s8 但用软件 mma（我们的 `mma_s8`，`common/mma.cuh:445+`，shuffle 模拟 ~0.95 TFLOPS 上限） | small_t_i8.cuh:310-312,448-455 已走 bf16 加宽 |
| m16n8k16 bf16/f16 + ldmatrix | FA-2 QK/PV | `__builtin_amdgcn_wmma_f32_16x16x16_bf16/f16_w32_gfx12`（gfx12 是 16x16x16，CUDA 是 m16n8k16，fragment 布局不同需按 HW 布局直读避免 shuffle） | ✅ wmma16/wmma16_f16 已用，bit-exact 验证过 |
| cp.async / LDGSTS（`cp_async<16,cg>`） | K/V、code/scale 多级管线 | HIP 无等价指令 → 普通向量化 load+store（编译器流水），cp_commit/cp_wait 为 no-op，靠 __syncthreads 保序（`common/memory.cuh:6-12,74-108`） | 性能降级点（D3 #1/#7） |
| mbarrier / arrive-expected-count | 图内同步 | 未用（重写内核不依赖 barrier 组） | — |
| cp.async.bulk / TMA / tensor map（sm_90+） | Blackwell 大块搬运 | gfx12 无 TMA → 大 tile 流式加载靠 L1/L2 直读 | 未实现 |
| CUDA Graph（capture/instantiate/update/upload） | 整 round 图重放 | hipGraph 可用但 `hipGraphExecUpdate` 更严（失败即整图重建，`decode_graph.cpp:125-135`） | 已实现（降级） |
| `__shfl_sync` 变体（xor/up/down/butterfly） | scale 广播/页表广播 | HIP wave32 有 __shfl；但 AMD 注释指出 runtime-lane shfl 广播不可靠 → 改 smem 直读（decode_t1_wmma.cuh:368-371） | 已处理 |
| `__byte_perm`(PRMT) / `__vsub4` | LUT 解码（Lloyd/E8/int4） | 需确认 gfx12 的 permute/byte 指令映射性能 | 待验证 |
| L2 行为 / `Cache::cg` 绕过 L1 | rowsplit/tile 流式 | gfx12 L2 策略不可控，cg 等价无（memory.cuh:75-79 Policy 忽略） | 低危 |
| `__grid_constant__` / `__launch_bounds__` | 常量参数/占用 | HIP 支持 launch_bounds；grid_constant 需 host 常量内存替代 | — |
| 96 KiB 动态 smem | prefill 单缓冲 | gfx12 64 KB/块 cap → 压到 40 KiB（Vt 转置省 K tile + 去 Q 常驻，prompt_bf16_wmma.cuh:6-9,106-128） | ✅ 已适配 |
| cooperative launch（GDN 预填充网格归约） | gdn_gating（引擎层） | 未核验 | — |
| elect_one / elect.sync / wgmma | 未用于 mma.sync 族 | — | — |

## D3. 我们当前实现的差距（对照原项目）

**总体判断**：attention 侧（prompt/decode bf16 路径）已用 gfx12 原生 WMMA 重写并保留原骨架（方向正确，效果明显：`decode_t1_wmma.cuh:3-9` 注释记录软件 mma 之前占 decode 步 93%、100k ctx 一个 decode 步 470ms）；但 **int8-KV decode attention（small_t_i8.cuh）的 QK 与三元 i8 线性（small-T/prefill）仍依赖软件 mma_s8 或 bf16 加宽**，MTP/DFlash 的图内整批验证在 HIP 树的状态未核验【推断】，这些是最大的性能/能力缺口。逐文件差距（attention 侧，子代理 0e7c275d 报告）：

- **prompt_bf16_wmma.cuh vs 原 prompt_bf16.cuh**：功能等价但性能结构不同——原项目 96 KiB smem 单缓冲 + cp.async 双重叠 + ldmatrix 流水逼近带宽饱和；AMD 版为凑 gfx12 64 KB cap 放弃 K 常驻与 cp.async（Q 不再常驻、每 ki 步重读全局 16B、每 kb 两次 `__syncthreads` 串行 stage，prompt_bf16_wmma.cuh:403-412,424-521,442-458）→ 原 3305 t/s 的带宽饱和不可达（预估 50-70%）。
- **decode_t1_wmma.cuh vs 原 small_t**：保留 split-KV partial 契约，但 **T=1 时只有 warp 0 干活**（QK 整段 `if(warp==0)`，:577-821，4 个 warp 只发挥 1/4 算力）；Bc=64/块 2 次 __syncthreads（原 32-key 块 2 次 + 128 次软件 mma）。
- **small_t_i8.cuh（HIP 版）**：原 producer/consumer 结构保留，但 QK 已改 bf16 加宽（small_t_i8.cuh:310-312,448-455）——**int8 m16n8k32 QK 硬件优势在 AMD 上消失**，VLoader 并行 dequant 流水（原 :537-588）也改为全块先 stage V 再串行；PackedKeys/PackedValues 家族仍在（:248-276,554-565）。
- **rk4v4-e8 / nvfp4 / k8v4 消费端 WMMA 内核缺失**：codec/append 已移植（kv_cache 目录含 e8_root/int8_g64/hadamard_d256/q4_0/nvfp4 + append），但 prompt/small-T 的 **WMMA 版消费内核缺失**，rk4v4-e8 只走 chunked small-T 兜底（causal_softmax_attention.cpp:409-412）。
- **decode_attention_gemv.cuh / decode_t1_simt.cuh**：AMD 侧新增的窄 T 兜底路径，原项目无对应物；32 KB smem 上限使长 ctx 退 chunked，O 阶段按 key 顺序重读 V（L2 敏感），无 tensor core。

### 差距清单（14 项）

| # | 差距点 | 原项目位置 | 我们实现位置 | 严重度 | 建议 |
|---|---|---|---|---|---|
| 1 | cp.async 双阶段重叠/单缓冲流水丢失（串行双 barrier） | prompt_bf16.cuh:191-205,353-362 | prompt_bf16_wmma.cuh:403-412 | 🔴 高 | 恢复 V(kb)↔QK 与 K(kb+1)↔PV 重叠（双缓冲 Vt 副本 + 显式 barrier） |
| 2 | Q/K 直读全局代替 smem 常驻 + ldmatrix 流水 | prompt_bf16.cuh:143-171,217-250 | prompt_bf16_wmma.cuh:424-521（每 ki 步 16B 全局读） | 🔴 高 | K 每 tile 先 stage 转置/按 HW 布局排布后 LDS；Q 常驻 |
| 3 | decode i8-KV attention 的 QK 走软件 mma_s8 / bf16 加宽 | small_t_i8.cuh:712-748（原生 m16n8k32.s8） | `common/mma.cuh:445`（shuffle 模拟）或 bf16 加宽（small_t_i8.cuh:310-312） | 🔴 高 | gfx12 无 int8 WMMA：反量化加宽到 bf16 喂 16x16x16 WMMA（保留 DRAM int8 读取）；或评估 v_mfma i8 路径；恢复 producer/consumer 并行 |
| 4 | rk4v4-e8 / nvfp4 / k8v4 消费端 WMMA 内核缺失 | prompt_nvfp4.cuh、small_t_k8v4.cuh、prompt_k8v4.cuh | causal_softmax_attention.cpp:409-412（chunked 兜底） | 🔴 高 | 补 int4-E8 / nvfp4 dequant→bf16 Vt + K 片段（codec 已有） |
| 5 | decode 主循环依赖 CUDA Graph capture/update/launch | decode.cpp / decode_graph.cpp:59-145 | hipGraph 移植（decode_graph.cpp:125-135，update 更严，失败即整图重建） | 🟠 中 | 参数化 kernel 用 kargs 更新；接受重建成本 |
| 6 | decode T=1 仅 warp0 干活（4× 算力浪费） | 原 small_t 全 warp 使用 | decode_t1_wmma.cuh:577-821 | 🟠 中 | 让 4 warp 各扛 16 列（4 个 16x16 C tile 并行） |
| 7 | 每 CTA 每 tile 双 __syncthreads + 无 cp.async | prompt_bf16.cuh:199-200,353-354 | prompt_bf16_wmma.cuh:408,412,585,609 | 🟠 中 | 合并 barrier；软件流水 |
| 8 | 三元 i8 small-T（4×PRMT + m16n8k32）无硬件对应 | t2_small_t_i8.cuh | linear/ternary/ternary_rowsplit_mma_small_t.cuh | 🟠 中 | bf16 加宽路线；或 SIMT/PRMT+FMA（保留 i8 激活带宽收益，丢 tensor core） |
| 9 | prefill 三元 GEMM（m16n8k32.s8 + magic-bias） | t2_prefill_i8.cuh:37-62,202-213 | ternary_rowsplit_mma_prefill.cuh | 🟠 中 | 同 8；3500+ 依赖 s8 MMA |
| 10 | 预填充 chunk 无 wave 对齐 / 无 graph 阶段化 | README.md:101-103（wave-aligned chunks） | causal_softmax_attention.cpp:554-556（串行 chunked） | 🟠 中 | 对齐 wave；graph 阶段捕获 |
| 11 | 96KB→64KB smem 挤压导致结构重排 | prompt_bf16.cuh:89-92（96 KiB） | prompt_bf16_wmma.cuh:6-9,106-128（40 KiB） | 🟢 中 | 接受；以带宽/重叠补回 |
| 12 | 物理页表 shfl 广播 / ldmatrix | 原 small_t 系 | 直接 block_table 读 / LDS.128 按 HW 布局（decode_t1_wmma.cuh:368-371 注释） | 🟢 低 | 保留 |
| 13 | L2/cg 策略不可控（Cache::cg 绕过 L1） | rowsplit_mma.cuh:50-56 | memory.cuh:75-79（Policy 忽略） | 🟢 低 | gfx 缓存 hint 或接受 |
| 14 | 旋转域 QK（Q/K 同旋转、不反旋转） | small_t_i8.cuh:345-373 | 保留 | 🟢 低 | 保留——与 bf16 加宽正交 |

> 注：`decode_t1_wmma.cuh:3-9` 自我记录——软件 mma 模拟的 bf16 decode 在内核切换前占 decode 步的 93%（100k ctx，470ms 步长），这是 AMD 移植必须绕开软件 mma 的最强论据。

---

## 附：KVMem 分支（沈三殊）与 base 副本

- `S:\NLP_Qwen\shensanshu-ninfer-kvmem` 是 iamwavecut NInfer-all **v0.11.0-rtx3090 基座**的 34 文件改动（`patches/README-改动说明.md:45-57`）：①KVMem 环/存储解耦（`paged_kv_cache.*`/`paged_kv_address.cuh`/`context.cpp`/`kv_store.h`/`decoder_state.*`，让"设备池 < 逻辑上下文"合法）；②host-backed 复用 + 惰性领用（`transactions/capture.cpp`、`materialization.cpp`、`pressure.cpp`）；③按工作集定池 + 启动守卫（`planning/startup.*`、`request_plan.cpp`）；④前缀身份/事务提交（`prefix_identity.cpp`、`commit.cpp`、`prefill.cpp`）；⑤显存 arena（`arena.*`）；⑥内核族 9 件（`causal_cache/{prompt_fp8,prompt_nvfp4,small_t_fp8,small_t_nvfp4,launch.h}`、`bf16_a16_tma_mma.cuh`、`sparse_moe_prefill_kernels.cu`）。**核心里程碑：让 KV 池不再要求 ≥ 逻辑上下文，配合 host-backed 检查点复用**——这是把长窗口塞进有限显存的上层策略，与内核层的 KV 量化正交。
- `D:\ninfer-hip-migrate\shensanshu\ambolio-base` 是上游 base 副本（仅含 4 个 codec，无 e8_root/append/d256_profile——即我们迁移的起点树比 iamwavecut 主分支旧）。

---

## 附：性能数字与可信度

- **5090 无投机 170.5 t/s**：`docs/performance/reference-2026-09.md:58`（Bonsai2-27B rk4v4，短对话；1K=170.8 / 32K=159.0 / 131K=134.6 / 261K=112.4）。带宽利用率：3090 94.1→674 GB/s、4090 108.4→774 GB/s、5090 170.5→1.22 TB/s = 各自 DRAM 峰值 **68~77%**（同文档 :41-44,19-22,30-33）。
- **5090 投机 316~408 t/s**：同文档 :59-60（DFlash2-5 378→408 短对话；MTP3 321 短对话、131K 217）；4090 MTP3 203 / DFlash2 244（bonsai2-27b-rtx5060ti-rtx4090.md:131-145）。推测超单令牌权重带宽上限（5090≈250 t/s 纯权重）的原因是每轮只读一次权重、产出 4~8 token。
- **RTX PRO 6000 DFlash2-5 270.6 t/s（8 并发 656 行）**：同文档 :656。
- **4090 无投机 107.8~108.4 / DFlash2 244 / MTP3 199**：同文档 :30-32。
- **4070Ti 180-210 t/s**（用户口径）：推算 = 投机摊销（见 B2）；纯 decode 在 672GB/s 会被权重带宽钉在 ~90 t/s。
- **prefill 3500+ t/s**：最接近的官方实测 = RTX 4090 Bonsai2-27B 9K token **3305 t/s**（8K/32K/64K = 3305/2867/2375，`docs/performance/bonsai2-27b-rtx5060ti-rtx4090.md:248-257`）；Qwen3.8 groupwise-int 3090 7.7K = 3274.7±11.3 t/s（`qwen3.8-27b.md:56-61`）；3090 Bonsai 8K/32K/64K=1442/1325/1111（同文件 :294）；TTFT 换算 5090 32K≈6.3K、131K≈4.3K（`reference-2026-09.md:71`）。端到端口径（含量化/io）才可能到 3500+。
- 三元解码带宽实测（评估用）：bf16 small-T 文本层 430~660 GB/s、SIMT GEMV 260~430 GB/s（3090，`t2_dispatch.cpp:15` 注释）；i8 small-T `t2_small_t_i8.cuh:4-8` 注释，Ampere m16n8k16 fp32-acc 比 m16n8k32 慢 4 倍。
- 接受率：MTP3 0.36~0.57（reference-2026-09.md:85,88）、DFlash2-5 0.24~0.43（:84,87）；每轮 2.06~3.10 token。

---
*报告完成。证据以文件行号为准；【推断】处已标注。*