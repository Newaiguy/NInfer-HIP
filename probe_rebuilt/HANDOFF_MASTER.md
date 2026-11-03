# 🚀 NInfer → HIP/gfx1201 移植 · 总交接文档（重排版，2026-10-06）

> 本文件是**从头到尾的项目总纲**：概览 → 目标 → 环境 → 已有成果（全部实测）→ 当前状态 → 坑点 → 下一步执行。新会话先读本文，再按「十、下一步」直接开干。所有数字都是实测，无猜测。

---

## 一、项目概览（30 秒读懂这是干什么）

- **任务**：把沈三殊/iamwavecut 的 **NInfer**（CUDA 推理引擎，官方 v3 模型 `Ternary-Bonsai-2-27B`，t2 三元权重 2.125bit）**移植到 AMD RX 9070 XT（gfx1201，ROCm 7.2, HIP）**。
- **模型**：Qwen3.5 27B，24 q / 4 kv（GQA 6:1），head_dim 256，64 层（16 full-attn + 48 GDN），vocab 248320。权重 t2_g128_fp16（iamwavecut bit0/bit1 codec：00→0, 01→+1, 10→0, 11→-1）= 7.2GB。
- **用法**：`ninfer_mini_nordc.exe <模型> [prompt] --ctx N --ids ids --max-new M --kv bf16 --no-graph`（`--tasks` 跑 capdiag 正确性；`--kv` 选项见 §五）。
- **衡量**：cap75/cap55 任务的**逐字正确性** + **decode t/s**（@1024 / @32k / @100k）。

## 二、目标与"生死线"（TARGETS，用户定义，不可动摇）

1. **生死线 = 无 MTP @100k decode ≥ 30 t/s**（"那个所谓生死线，我这次说清楚必须是不带 mtp 的"）。
2. **对标**：沈三殊/原版 NInfer 的 N 卡速度（不是 llama.cpp；llama.cpp 是不同设计）。
3. MTP 只在过了生死线后作**放大器**（当前 round 机制坏，接受率 3/3 但极慢 3.47@100k）。
4. 用户近期指令：**"移植不行就全部重写核心，读 AMD 文档，自己开发，目标还是 NInfer 速率，不计成本"**；**拒绝"归档/接受现状"**——没跑通就是没跑通，继续。

## 三、物理账（所有路径的数学天花板，先摆清楚）

```
RX 9070 XT：HBM 644 GB/s（DRAM 纯流式探针实测 614.8 GB/s = 95.5%）
@100k 每步带宽：权重 7.2G + KV(bf16) 6.55G = 13.75G ÷ 644 = 21.3ms = 46.9 t/s 物理上限
30 t/s = 33.3ms/步 → 需综合带宽效率 ≥ 64%
当前实测 47.9ms/步（20.89 bf16）/ 46.8ms（v9 默认 21.39）= 45-46% 效率 ← 差距就在这
```

**结论**：30 物理可达（46.9 上限），差距 = 内核效率（GEMV 与 attention 各 ~50%），不是硬件不行（615 GB/s 探针证明卡能打满）。

## 四、环境与工具链（下次会话必读，E 盘重装的血泪）

```
VS BuildTools 2022 → E:\Microsoft Visual Studio\2022\BuildTools（MSVC 14.44.35207）
Windows SDK 10.0.26100.0 → E:\Windows Kits\10\
vcvars64 → E:\...\BuildTools\VC\Auxiliary\Build\vcvars64.bat
ROCm 7.2 → C:\Program Files\AMD\ROCm\7.2\bin（hipcc, gfx1201）
模型 → **E:\ninfer-models\Ternary-Bonsai-2-27B-ninfer-v3.ninfer**（2026-10-07 从 S 盘拷贝，SHA256 一致；S 盘原路径 S:\NLP_Qwen\WaveCut-... 仍可用）
ids_100000/32768 → D:\ninfer-hip-migrate\ids_*.txt；probe ids_1024 → milestones\...\probe\ids_1024.txt
```

**构建链（每次改完按此走）**：
```bash
# 编译 .cu：python probe_rebuilt\compile_one.py <rel>.cu   → build_nordc\<stem>.o
# 编译 .cpp：python probe_rebuilt\compile_one.py <rel>.cpp → .obj
# 换 lib（必须先 swap 再 link！）：
python probe_rebuilt\swap_lib.py <rel>
# 链接：$env:NINFER_NORDC="1"; python probe_rebuilt\link_exe.py → build\ninfer_mini_nordc.exe
```
⚠️ 快捷键：`Remove-Item build_nordc\<stem>.o`（清旧 obj 防 stale 链接）→ compile → swap → link。
⚠️ mini_main.cpp 在 `milestones\20260928_decode26_prefill431\probe\`（非 ninfer/src！），用 `probe_rebuilt\build_mini_main.py` 单独编译（cl/MSVC）→ swap → link。
⚠️ 杀残留 ninfer_mini 进程再链接，否则 permission denied。

**参考源码**（移植的真正来源）：
- `S:\NLP_Qwen\iamwavecut-ninfer-all\src\ops\kv_cache\{int8_g64_codec,e8_root_codec}.cuh`（已移植）
- `...\src\ops\kv_cache\append\{kernel,launch}.cu(h)`（已移植，打包 i8v 变体）
- `...\src\ops\softmax_attention\dense\causal_cache\small_t_i8.cuh`（打包 QK 模板，含 load_k_tile/expand16）
- `...\tests\ops\test_kv_cache_append.cpp` L575-755（E8 key 位精确 oracle）
- 引擎 base：`D:\ninfer-hip-migrate\shensanshu\ambolio-base`

## 五、当前引擎状态（2026-10-27 更新，GSQ 乱码主线 ✅ 已解除）

> **GSQ IQ3_S 乱码已彻底解决（2026-10-27）**：根因 = GDN value/z/conv-v 缺 untile（转换 bug）。
> 模型现在输出完全正常（"Hello! How can I help you today?" / "The capital of France is **Paris**." /
> 完整诗歌 / 120-token 结构化长文），decode 22-34 t/s。详见 build/HANDOFF_20261027.md。
> 10-26 定案（o_proj input_columns gather）只解决了一半；value/z/conv 行序才是 prefill 后乱码主因。
> 以下主表是 10-06 的 Bonsai bf16 基线状态，GSQ 状态见 HANDOFF_20261027.md。

| 项 | 状态 |
|---|---|
| **bf16 默认 decode** | @1024 **34.9** / @32k **28.9** / @100k **21.39 t/s**（v9 GEMV 默认）|
| cap75/55（bf16）| **逐字正确**（"The capital of France is **Paris**."）|
| 全 TU 编译/链接 | ✅ 绿 |
| GEMV 默认 | **v9**（512B/指令满宽读 + 寄存器解码 + act 预载），env 默认 ON |
| 存储默认 | **bf16** |
| **KInt8 WMMA prompt（B17）** | **cap75/55 逐字正确**；@100k prefill 846s（旧 chunked 85min → **7×+**）|

**GSQ IQ3_S 乱码主线（10-13 ~ 10-26 定案）**：
- 权重层 3 个 artifact bug 已修（10-16，见 HANDOFF_20261016）：gdn/z DIRECT 交织、norm 族少 1.0
- **最终根因（10-26）**：引擎 GDN output 缺 `input_columns` 列置换 → **已修 3 处 + 全量重编**，
  引擎 o_proj == CPU gathered cos=0.9519（修复正确实证）
- 当前：引擎可完整跑通（不再崩/死循环），但输出仍乱码 → 剩余问题见 HANDOFF_20261026 §六
- 速度参考（乱码期）：prefill ~56 t/s、decode ~29 t/s（GSQ，修复后首次全跑通）

**cap 任务的原始语义**：cap75 = 80-token prompt、cap55 = 52-token prompt，期望输出 "The capital of France is ..." 系列。`finish=3`= 精确完成；`finish=1` + 无文本 = 异常。**cap75 比 cap55 更难**（更长上下文，量化误差更易翻转答案）。

## 六、成果时间线（实测里程碑，按会话顺序）

| # | 阶段 | 关键数字 |
|---|---|---|
| B1 | 移植打通（t2 加载 + decode 基本可用）| @1024 28.1 / @100k 19.75 |
| B2 | MMA prefill（prompt 加速）| prefill 412→257 t/s |
| B2.5 | LUT 解码 + 双组循环（噪声级，弃）| @1024 32.4 → 33.67（v4 转正）|
| B3 | **GEMV v4 转正**（4 组/迭代 + LUT）| @1024 33.67 / @100k 21.49 |
| B4-B5 | fp8 止损（prefill bug 锁死）；rk4v4-e8 子代理规格产出 | — |
| B8 | `mma_s8` = `__builtin_trap()` 实锤（**gfx1201 无 int8 WMMA**）| rk4v4 prefill 全零根因 |
| B11-B13 | **bf16-QK 重构**（用 mma_bf16 替代 mma_s8 = gfx12 原生 WMMA，验证 max_err=0）；rk4v4-e8 端到端打通 | cap75/55 逐字，但 **decode 20.03 < bf16 20.89（净亏损）**|
| B14 | 全 GEMV 变体 A/B（v4x4/v5/v8/WMMA-T1）——访问模式/去 LUT 都不是墙 | 全 ≤ v4，**"结构性上限"（后被推翻）**|
| B15 | **DRAM 探针 614.8 GB/s + FMA 密度探针**——卡能打满、4-FMA/字节解码非瓶颈 | "30 不可达"作废 |
| **B16（上一轮）** | **v9 = 512B/指令满宽读突破**；真实 int8 全对（cap75 ✓）；rk4v4 WMMA decode 骨架（cap55 ✓、37.9@1024）| v9 @100k **21.39** |
| **B17（2026-10-07 上午）** | **KInt8 WMMA prompt 打通**（prompt_bf16_wmma.cuh 加 KInt8 模板：Q 旋转 staging + K/V G64 反量化，57KB smem 在 64KB cap 内）；resolve_route 放行 Int8Group64 大宽度 → Prompt | int8 cap75/55 **逐字正确**；int8 @100k prefill **846s**（旧 chunked 85min → **7×+**）；bf16 回归不破坏 |
| **B18（2026-10-07 下午）** | **KInt8 decode 接入 decode_t1_wmma**（Q 旋转 staging 共用 KInt4E8 分支、append 写旋转 int8 K + G64 量化、Vt/QK 反量化）；**decode gate 默认翻转 ON**（prefill-WMMA 兜底 @100k NaN + 2.3 t/s → decode_t1_wmma 11.8 t/s 正常文本）| int8 cap75/55 **逐字正确**；int8 decode @32k/65k/80k/92k **全部正常文本**（11.8/10.0/8.7/7.5 t/s）；**int8 @98k+ NaN（阈值 92k~98k 之间，排查中）** |
| **B19（2026-10-07 下午）** | **recurrent GDN 默认**（gated_delta_net.cpp：chunked WY/WU 3 内核×(T/64)×48 层 launch 风暴 vs 单发 recurrent 内核；`NINFER_GDN_CHUNKED=1` 回滚）| **cap75/55 逐字正确**；prefill @2048 403→**529 t/s (+26%)**、@8192 20.3→**16.1s**、@100k 393→**328s (+16%)** |
| **B19b** | **mlp 慢因实锤=算力上限**：NINFER_TERN_GPU_TIME 实测 gate_up(34816×5120×T1024)=10.3ms/层=**35.4 TFLOPS**=WMMA2 峰值；down=5.7ms/层。**GEMM 已跑满，mlp 无余量** | |
| **B20（2026-10-07 接手）** | **两个 ARCH 复核探针全部实测**：① **P2-2 实锤：gfx1201 原生支持 i8/fp8/bf8/i4 WMMA**（10 项探针全 PASS；`mma_s8` trap = 移植层缺口非硬件；neg 标志=符号开关必须编译期常量）；② **P2-1 实锤：矩阵单元健康 163.6 TFLOPS**（纯 WMMA 满占用），流式 bf16 GEMM（零反量化）仅 39.2 ≈ 引擎 35 → **35 ≠ 矩阵峰值，墙在"权重→碎片加载管线"** | 探针：bench_wmma_i8_fp8_gfx12.cu / bench_bf16_gemm_calib.cu |
| **B21（2026-10-08）** | **P0-2 修复完成并双验证关闭**：根因 = gfx1201 `rsqrtf(Inf)` 返回 NaN（CUDA 返回 0）——int8 KV 误差长上下文累积 → 激活巨值 → rmsnorm `Σx²` 溢出 → inv=NaN → 整行污染 → logits 全 NaN → 坍缩 "!"。修复 = `rmsnorm_inv()` clamp 全部 7 处 rmsnorm 内核。验证：@95232 恢复正常文本（logits 位模式 3039 种真实值）+ **@100000 正常生成**（修复前必坍缩）+ bf16/int8 cap 回归 ✓。黑屏根因也实锤 = 探针 printf 洪水（非硬件）。注意：`ninfer_nan_count`（ops/common/nan_triage_probe.cu）和 layer-nan 打印留在代码里由 NINFER_NAN_TRIAGE 门控 | 记忆 int8-nan-investigation + P02_EVIDENCE.md |
| **B22（10-09）** | **MMA S8 原生支持落地**（B20 探针 → mma_s8 实现）；**B23** 会话收官：27.3 t/s、分解账、死路清单、重启入口（HANDOFF_B25_FINAL）； | |
| **B24-B25（10-09）** | **attention staging 突破** 28.42 t/s（K+V+scale 满宽 staging；clock64 证明散读 118GB/s=19% 真墙）；staging 500× 之谜（128B 修复崩了已回滚）；graph 模式白拿 +17%（27.3）→ **今后测试默认开 graph** | HANDOFF_B26/B27 |
| **B26-B29（10-10~10-11）** | **MTP/DFlash2 投机链路全跑通但接受率 0-15%**（int8 vs bf16 对照 → 排除 KV 路径，锁定 hidden 流）；B33 lucebox 对照实锤：同一 9070 XT 官方 lucebox accept 88.9% vs 我们 3% → **三元模型让投机失效，非移植 bug**；rl4d 独立轨道 | HANDOFF_B27~B33、radiance-libr4d-reference |
| **B34+ GSQ 乱码主线（10-13~10-26）** | **切换到 GSQ IQ3_S 模型（qwen3.8 27B）测真实文本质量 → 发现乱码**。三天定位 3 个 artifact 权重 bug（10-16）：gdn/z DIRECT 交错 35 段 + attention q/k_norm 少 1.0 ×32 + RMSNorm 族少 1.0 ×129。patch 后速度暴涨（prefill 19.5→61，decode 6.6→31）但仍是乱码/循环。"模型没问题"实锤（官方 lucebox Hello 正常）。**10-26 决定性定案：乱码最终根因 = 引擎 GDN output 缺 `input_columns` 列置换**（官方文档明示的 tiled value-head 约定；我们引擎 Weight 缺字段 + gguf_linear_add 从不 gather）。修复 3 处 + 全量重编后 o_proj == CPU gathered cos=0.9519。**详见 HANDOFF_20261026.md** | build/HANDOFF_20261014/15/16/17_1025/26、memory decisive-20261026 |

**当前未解（继续排查）**：
- **int8 decode @98k+ NaN**（B20 探针证据链已收敛，见下）：
  - 阈值实测 = **≤95232 坍缩**（int8 @95232 = "!!!!!!!!"；bf16 @95232 正常英文 → int8 专属）
  - 首坏绝对位置 **93888 = 页 1467 边界**，3 次跑测复现；append 输入 k/v 自 93888 起 NaN 洪水
  - prefill WMMA attention（KInt8）QK/P/PV/OUT 探针全部有限 → **attention 内部无 NaN**；decode HUGE K scale @1024 就在（读未写区域，被 mask 挡）
  - 结论：**NaN 是累积漂移最终结果，最初起因 = int8 append/反量化在页 1467 起的某个静默值错误**（值错但有限 → QK 有限 → x 漂移 → 某 GDN/MLP 溢出成 NaN → 洪水）
  - 已接线 nan-triage（`NINFER_NAN_TRIAGE=1` 每层 attn/mlp 后扫 x）；append 探针已改 ≤16 行门控
  - ⚠️ **机器硬件不稳定**：黑屏两次在 int8 长跑时（WHEA PCIe Root Port AER，非探针代码）；F 盘克隆残卷 NTFS 噪音。**机器稳定前不跑长测试**；先查 GPU 供电 + BIOS PCIe Gen4→Gen3 降档
- **decode 性能仍低于文档**：bf16 @32k 15.1 t/s（文档 28.9）、@100k 11.8（文档 21.39）。待 profile。
- prefill：recurrent GDN +16% 已落地；**attention O(T²) 部分**（@100k ≈ 130-170s）+ int8 attn K 反量化冗余（4×）待压；**矩阵吞吐墙已定位 = 权重→碎片加载管线（P2-1，非矩阵单元）**。

## 七、关键坑点（勿重复踩）

1. **gfx1201 无 int8/fp8 WMMA**：`mma_s8` 是 `__builtin_trap()`（mma.cuh L449）；fp8 WMMA 同。量化 prefill 的 QK 必须走 bf16 加宽（mma_bf16）。**int8/fp8/rk4v4 的量化和 QK 都是这个架子的死穴**。
2. **量化 KV 慢 ≠ 读取宽**：SIMT int4 解码（nibble 拆 + G32 scale 运算）ALU 受限；rk4v4 decode 20.03 < bf16 20.89。attention 的 SIMT 标量 QK 是慢的主因。
3. **GEMV 的 226 GB/s 是 v4(SIMT) 的局部最优**：访问模式（v4x4=128B）、去 LUT（v5）、rows/warp（v8）、WMMA-T1 全部实测更慢或不快；**v9（512B/指令 + 寄存器解码 + act 预载）才是赢家**，且 FMA 探针证明解码计算不构成瓶颈。**继续压 GEMV = 照 v9 的思路向量化 act，而不是回到 SIMT/LUT 微调**。
4. **mini_main 的 `--kv` 只认 bf16/int8/fp8/nvfp4/k8v4/rk4v4-e8**（mini_main.cpp L138-143，`--kv` 短参；`--kv-dtype` 走 serve_options）：写错选项会**静默落回 bf16**（曾导致"int8 cap 对"假象）。改 mini_main 用 `build_mini_main.py`。⚠️ 注意：本轮才给 mini_main 补上 `int8`（此前 `--kv int8` 曾静默落 bf16）。
5. **共用代码**：cap55 对但 cap75 错，先查是否量化精度 vs 引擎 bug——用「cap75 换成 bf16 是否对」二分；不要一上来怀疑跨页/竞态（已证 60/80/100 token 恒定 27-28% = 纯量化误差）。
6. **edit 工具**：`} else {` 整块替换易吞尾（经历两次）；**读文件后再 edit**；`old_string` 有歧义用更长锚点。
7. **构建**：先 swap 再 link；杀 ninfer_mini 进程；清 .o 防 stale；`PYTHONIOENCODING=utf-8`。
8. **已知死路（勿再碰）**：kv-dtype fp8/int8/nvfp4/k8v4 全实测慢（int8 13.9@32k、fp8 10.6@32k）；DFlash2（q4 shape 缺）；MTP（round 坏）；探针对齐（同步计时伪影）；8 行/CTA；PQ2 转换（无 ternary recipe）；24.51 之谜（不可复现，以 21.43 为基线）。
9. **（10-26 新增）改 `Weight` 结构 = 全量重编**：`Weight` 进 `std::variant<...>`，加字段（如 `input_columns`）改 `sizeof` → 旧 TU 解析 variant 错位 → 运行期怪错（`unsupported parent profile`、`q4-shape n=0`）。**只换 3 个 TU 不够，必须 full_rebuild 全量重编**。
10. **（10-26 新增）cl 编译必加 `/DUTF8PROC_STATIC`**：Windows 下 utf8proc.h 无此宏用 `__declspec(dllimport)`，而 utf8proc.c 是静态编进 lib → tokenizer 构造时跳错地址段错误。compile_one.py 和 full_rebuild.py 都已修。
11. **（10-26 新增）`ggml_vec_*.cu` 调试符号**：`g_vec_rdbg/g_vec_wdbg` 每 TU 各定义一份，device 符号跨 TU 冲突/undefined。`ggml_bridge_vec.cuh` 的 device 写入处（506/578 行）已加 `#if !defined(NINFER_VEC_DEBUG_OFF)`；15 个 vec TU 编译统一 `-DNINFER_VEC_DEBUG_OFF`。
12. **（10-26 新增）lib 重建用 `rebuild_lib_421.py`**（以 pre_rcs.bak 421 成员为权威清单，旧 `.o` 名映射新 `.cu.o`，vec 用 debugoff）。不要用 full_rebuild 内部的 glob（会塞进 probe/test/_bak 污染）。
13. **（10-26 新增）full_rebuild 自动 link 输出 `ninfer_mini.exe`（非 nordc）**；nordc 必须手动 `NINFER_NORDC=1 python probe_rebuilt/link_exe.py`。
14. **（10-27 新增，GSQ 乱码最终根因）GDN 的 value/z/conv-v 段必须 untile 成 grouped**：官方 GGUF 的 GDN value head 是 **tiled** 存储（value head vh 按 (key_head, repeat) 排列），官方转换器用 `untiled_rows` 还原成 grouped（`P[h]=(h%3)*16+h//3`, 128 行块）；我们的转换器 `qwen3_5.py gdn()` 漏了这三处（a/b/log/dt 却已 untile → artifact 内部自相矛盾）。引擎内核 `qk_head(vh)=vh/3` 按 grouped 配对 → tiled 行序全错位 → state/on 错 → 即使 o_proj gather 修好仍乱码。**凡是涉及 GGUF GDN value-head 行/列，先确认 tiled vs grouped，再谈转换/对拍。** 修复脚本 `build/patch_gdn_value_z_untile.py`；治本要改转换器 gdn()。

## 八、使命（为什么不能停）

- **用户明确**：不接受"不可达"，要**重写核心跑满这张卡**，目标 NInfer 速率，不计成本。
- **数据支撑**：卡能打满 615 GB/s（探针实锤）；v9 已把 GEMV 推到 512B/指令；FMA 探针证明解码不是墙。**30 可达，还差内核效率**。
- **两个主攻方向**（见下）：① 给 int8/rk4v4 KV 造高效 prompt 内核（prefill 85min→min 级，打通 KV 压缩的完整收益）；② attention decode 继续压（WMMA + 满宽 KV 读）。

## 九、rk4v4-e8 移植完整规格（子代理产出，存档）

- 存储：`RotatedInt4KeyInt4ValueE8` = `{DType::U8,128,DType::FP16,4}`(K) + `{DType::U8,128,DType::FP16,8}`(V)，head_dim==256；280B/token·head（1.83× 压缩）
- K：E8-lattice snapped int4 + G64 scale，**旋转存储**（append 时 hadamard）；V：packed int4 + G32 scale，**不旋转**
- 已接线：枚举值 7 / layout / CLI(rk4v4-e8) / 路由 / append 打包写（kv_cache_i8_family_store_key_group<Int4E8>）/ SIMT decode KInt4E8 / WMMA decode KInt4E8（QK K 反量化 + Vt 暂存 + Q 旋转）
- **已实锤的边界**：int4 精度在 cap75 不够（27-28% 误差 → 答案翻转）；decode 无净收益（SIMT ALU 受限：20.03 vs bf16 20.89）
- 参考：`e8_root_codec.cuh`（240 根 E8 表）+ `small_t_i8.cuh` 的 load_k_tile/expand16

## 十、下一步执行（新会话从这里直接开干）

> 🆕 **2026-10-27 更新：GSQ IQ3_S 乱码支线已彻底解决（见 build/HANDOFF_20261027.md）。**
> 乱码最终根因 = GDN value/z/conv-v 缺 untile（转换 bug），已 patch artifact 修复。
> 模型输出完全正常（Hello / capital of France / 诗歌 / 120-token 长文 4 类验证全过），
> decode 22-34 t/s、prefill 59-77 t/s。**GSQ 支线当前停在这里：**
> 1. **32k/100k 长上下文验证**（cap 类测试现在能出真实答案了；ctx-256 边界 bug 记忆：必须 ctx 512+）
> 2. **正式测速基准**（文本质量已过关；待用户批准再跑）
> 3. **GitHub 发布**（需明确授权，绝不擅发——用户反复强调）
> 4. 治本：`ninfer/tools/convert/qwen3_5.py` 的 `gdn()` 补 untile（value/z/conv-v），以后重转不踩坑
> 5. 可选：临时 dump bin 清理、`_run_gsq.bat` 探针清扫
>
> 以下 P0-1/P0-2/P1 是 **Bonsai bf16 性能主线**（10-07 架构重审后的优化任务），与 GSQ 支线不同轨，按需推进。

> ⚠️ **2026-10-07 架构重审后：主路线已变。** 完整设计见 `ARCH_MASTER.md`（总纲）+ `ARCH_ORIGINAL_PROJECT.md`（原项目）+ `ARCH_COMMUNITY_BENCHMARK.md`（社区对标）+ `ARCH_AMD_GFX12.md`（硬件研究）+ `ARCH_REVIEW_BASELINE.md`（实测基线）。
> **核心结论**：decode 是带宽问题（效率 26-48% vs llama.cpp 80-100%），prefill 是算力问题（35 vs 官方 195 TFLOPS）。30 t/s 物理可达（llama.cpp 同卡 49.4 铁证），主线 = 修带宽效率，不是投机/量化/微优化。

### ✅ P2-2（已完成，B20）：复核"gfx1201 无 int8/fp8 WMMA" —— **结论：支持，trap 是移植层缺口**
- 探针 `bench_wmma_i8_fp8_gfx12.cu` 10 项全 PASS（iu8/fp8/bf8/iu4/bf16 编译+运行+数值）
- 实现参数：neg 标志 = 有符号开关（编译期常量，signed int8 置 true）；i8 lane 布局 = bf16 实测布局一致
- 落地：引擎 `mma.cuh` 的 `mma_s8`/`mma_fp8_e4m3` 可按 `mma_bf16_hw` 同款重打包实现（待做，见下）

### ✅ P2-1（已完成，B20）：矩阵吞吐校准 —— **结论：矩阵单元 163.6 TFLOPS 健康；墙在碎片加载管线**
- 纯 bf16 WMMA GEMM 探针 `bench_bf16_gemm_calib.cu`：Mode A 满占用 163.6 / Mode B 流式 39.2 / 引擎三元 35
- 三元解码非瓶颈，prefill 提速 = GPUOpen wide-K 双 K 融合模板（宽位合并读 + LDS 暂存）

### 🎯 P0-1（最高优先）：decode attention 满带宽读 KV
- **现状**：decode_t1_wmma @100k ~74ms/step attn，效率 ~18%；理论 10.65ms
- **做法**：①KV 布局 cache-line(128B) 满宽读；②消 int8 K 反量化 4× 冗余（K 一次反量化进 smem 共享）；③GQA 特化只算 6 行/head（现状 warp0 干活 4× 浪费）；④s_waitcnt loadcnt 软件流水；⑤权重 streaming cache hint
- **预期**：attn 74→15ms，单项 11.8→~25 t/s

### 🎯 P2-2（半天）：复核"gfx1201 无 int8/fp8 WMMA"
- ✅ **已完成（B20，见上）** → 结论：硬件支持，trap 是移植层缺口；落地 = 实现引擎 mma_s8

### 🎯 P2-1（半天）：矩阵吞吐校准探针（prefill 最大杠杆前置）
- ✅ **已完成（B20，见上）** → 结论：矩阵单元 163.6 TFLOPS 健康，墙在碎片加载管线

### 🎯 P0-2：int8 decode @97k+ NaN 修复
- 阈值 92k~97k 之间（@92k 正常 @97k NaN，bf16 无此问题）；用 rocprofv2 定位

### 🎯 P1：decode GEMV 对齐（30 线补全）
- 照原项目 R8W1（每行一 warp + 40-136 加载在飞行）+ llama.cpp mmq-config-rdna4（128B cache-line tile + MMQ_ITER_K）+ **wave64 专编**（与 WMMA 分编译单元）

### 之后：P2-3 prefill attention flash 化 → P3 MTP（底数 30 后）

### ⚠️ 底线原则（用户教训）
- **不做任何"归档/停止"动作**——没跑通就继续。
- 先做通一个再谈下一个；汇报用实测数字；不背着自己改方向。
- 每次构建保持编译绿；bf16 基线（@1024 34.9 / @100k 21.39 / cap 逐字）是最低保障。
- **系统层免费午餐先做**：关 GPU ECC（amdgpu.ras_enable=0，+~10% 带宽）；power state 用 profile_standard 别用 peak；确认 SMU 版本。

---

> 模型 `S:\NLP_Qwen\WaveCut-Ternary-Bonsai-2-27B-NInfer-v3\Ternary-Bonsai-2-27B-ninfer-v3.ninfer`；ids：`D:\ninfer-hip-migrate\ids_100000.txt` / `ids_32768.txt`；cap 任务 + ids_1024 在 `milestones\20260928_decode26_prefill431\probe\`；探针工具（bench_dram_bw/bench_fma_density/bench_gemv_access + 各 build_*.py）在 `probe_rebuilt\`。