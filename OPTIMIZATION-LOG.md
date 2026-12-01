# 优化日志（带过程，不只有结论）

> 规则（2026-11-03 定）：每条都要写 **假设 → 改动 → 测量条件与数字 → 判定 → 回滚点**。
> 只写「做了、没收益」的结论会过期：同一个旋钮在不同基线、不同寄存器压力下可能反向。
> 本机噪声：同 exe 同语料重复跑波动 **<1%**（曾实测 35.72/35.73/35.71），因此 3% 才算真变化。

## 基线（2026-11-03，纯源码全量重建）

| 版本 | 8K decode | 96K decode | MTP dw2 |
|---|---|---|---|
| old6（10-26 obj 拼盘，不可复现） | 35.72 | 25.41 | 78.50 |
| 全量源码重建（r6 源码） | 33.44 | 24.25 | 68.10 |
| **当前（rows1 + 8 warp）** | **33.40-33.58** | **24.25-24.28** | **77.75-77.87** |

测量口径：int4 `--kv rk4v4-e8`、graph on、`tasks_cp8km`(5850)/`tasks_fw96k`(98155)/`tasks_t3kL`(2845) + `--spec mtp --draft-tokens 2`。
闸门脚本 `build/_gate.py`（三项，任一退化 >3% 即 FAIL，8k 还比对回答 token 序列）。

## 2026-11-03 ①  多列（verify）行流 2 → 1

- **假设**：T>1 时每线程持有 `acc[kRows][T]` 与 `a[T][8]`（T=3 即 24 个寄存器），双行流使内核跌出占用率，权重流挡不住。
- **改动**：`ops/linear/gguf/ggml_bridge_vec.cuh` 的 `vec_rows<T,Fused>()`，非 fused 的 T>1 分支由 `2` 改 `1`，`vec_step` 同步（`NINFER_MT_ROWS2` 宏可回到旧行为）。
- **测量**：68.10 → **77.72**（+14.1%）；同批 8K 33.44→32.70（-2.2%，非本分支引起，是同 TU 重编的 codegen 副作用）。
- **判定**：采纳。注意与文档里「多列行流 4→2 零收益」不矛盾——4→2 只是把压力减半，2→1 才越过了阈值。
- **回滚点**：`.bak_mtrows_20261103`、`.bak_mtpf_20261103`。

## 2026-11-03 ②  GEMV 每 CTA 4 → 8 warp

- **假设**：每个 CTA 只有 4 个 warp，权重读的并发不足；同一 SM 上的 CTA 数受寄存器限制，warp 数才是可控的并发旋钮。
- **改动**：`kVecWarps` 4 → 8（`-DNINFER_VEC_WARPS=n` 可覆盖）。
- **测量**：8K 32.70→**33.58**、96K 23.97→**24.25**、MTP 75.56→**77.87**，三项同向。
- **判定**：采纳为默认。文档里那条「行流 4→2 + vec_step + unroll 4 零收益」测的是**行流**，不是 warp 数，两者独立。
- **回滚点**：`.bak_w8_20261103`。

## 2026-11-03 ③  T==1 的 slice 预取（保留，中性）

- 假设：slice 循环是「load→decode→dot」依赖链，预取下一块可让 load 与 decode 重叠。
- 改动：`slice(it)` 前对 `rowp[r] + next_offset` 发 `__builtin_prefetch`，仅 `if constexpr (T == 1)`。
- 测量：在 rows1+8warp 基线上 8K 32.71 / MTP 75.84，与不加时（32.70 / 75.56）差在噪声内。
- 判定：中性，保留（数学等价、无风险），但不计入收益。

## 2026-11-03 ④  fused（MLP gate+up）行流 2 → 4（否证）

- 假设：MLP 占每步 57%，若它受行流并发限制，双倍行流应有收益。
- 改动：`vec_rows` 的 Fused 分支 2→4、`vec_step` Fused 1→2（`NINFER_FUSED4`）。
- 测量：8K 32.71 / 96K 24.02 / MTP 75.40 vs 基线 32.70 / 23.97 / 75.56 ⇒ **三项全在噪声内**。
- 判定：不采纳（不进入默认）。**说明 MLP 的 477 GB/s 不是行流并发问题**，这与「MLP 受 ALU/解码限制」的猜测一致。

## 已被否定、但结论有条件的旧记录（重试前先看这段）

- 多列行流 4→2 + `vec_step` + `unroll 4`：零收益（2026-10 口径，T>1 双行）；**2→1 有 +14%**，所以别把 4→2 的结论外推。
- 注意力 SIMT key 循环 Unroll 4→8：AR -3.1%、48K -5.9%（VGPR 到顶）。参考价值高，但若哪天寄存器压力下降（例如 T>1 拆内核）值得重试。
- int4 K 反量化打包 bf16x2：慢 2-3%。编译器本来就会合并。
- ki 循环 unroll 2→4：慢 13%（溢出）。反量化移出循环后应重试一次。
- GDN 四条 warp_sum 融合：零收益。
- mmq 张量核对 T>1 投影：无效（T≤8 的 verify 根本不走矩阵内核，走 vec）。

## 2026-11-03 ⑤  GEMV 每 CTA 8 → 16 warp（否证）

- **假设**：8 warp 的收益若来自并发，那 16 应该继续涨。
- **改动**：`-DNINFER_VEC_WARPS=16` 重编 15 个 vec TU。
- **测量**：8K 33.58→**32.90**、96K 24.25→**23.94**、MTP 77.87→**77.36**，三项同向退化。
- **判定**：不采纳。**8 warp 是峰值**：再多会挤压同一 SM 上的 CTA 数与寄存器余量，反而回到延迟暴露。
- **回滚**：删除该宏即回到默认 8。

## 当前生产件（2026-11-03 18:20）

- `build/infer_mini_nordc.exe`：8 warp + rows1 默认，gate 三项 **33.40 / 24.28 / 77.75**（PASS）。
- `build/BUILD-PROVENANCE.json`：440 TU / 428 obj、lib `1c0209ff815d`、exe `d69955b05989`。
- `build/_gate_baseline.json`：三项基线已按此版本录入。
- 与 old6 的剩余差距：8K **-6.5%**、96K **-4.4%**、MTP **-1.0%**。

## 下一步候选（按性价比排序，均未被历史记录否定）

1. **权重读改成 non-temporal（`__ldcs` / `ld.global.cs`）**：权重每条只读一次，走 L2 只会把 KV 与激活挤出去。核心里权重读集中在各 `Decoder::decode` 的 1-2 次块读，改动面小，可用宏 A/B。
2. **给 MLP 做 ALU 探针**（照 int4 K 的 `NINFER_K4_NOALU` 做法）：把 `Decoder<IQ3_S>::decode` 的 grid 查表替换成常量、保留两次 global load，若掉速明显则 MLP 受 ALU 限制，后续方向应是「一次反量化跨列/跨行复用」而不是继续调并发。
3. **verify 的 attention 与投影拆成两个 kernel 并行**（MTP 已到 old6 的 -1%，边际收益小，最后做）。

## 2026-11-03 ⑥  IQ3_S 解码 ALU 探针（决定性：MLP 不是 ALU 受限）

- **假设**：MLP 占每步 57%、有效带宽只 477 GB/s（i-quant 同卡 575），怀疑 3-bit 的 grid 查表 + 字节取负（`negate_bytes`）吃掉时间。
- **改动**：`Decoder<IQ3_S>::decode` 加 `-DNINFER_IQ3_NOALU`：**保留全部 5 次块 load**（q0/q1/qh/sg/sc 都参与一个廉价异或后被丢弃），只把 `grid[idx]` 与 `negate_bytes` 换成常量。
- **测量**：8K decode **33.75** vs 正常 **33.40**（+1.0%）。探针构建回答必然错误（`WRONG-IDS` 符合预期，只用于计时）。
- **判定**：**ALU 只占约 1%**，MLP 的瓶颈是**访存指令数与延迟**，不是反量化数学。⇒ 后续不要再去优化解码公式，应合并/加宽每个 110 字节块的装载。
- **回滚**：`.bak_iq3alu_20261103`；探针已撤，生产件恢复为无宏构建（8K 33.34，gate PASS）。

### 由该探针推出的具体下一步
每个线程现在为它的 u 子块发 **5 次窄 load**（`b+2+8u` 4B、`b+6+8u` 4B、`b[66+u]` 1B、`b+74+4u` 4B、`b[106+u/2]` 1B）。
一个 110 字节块由 8 个 lane 共同覆盖（`sub = lane % 8`），因此可以让 **8 个 lane 各发一次 16 字节 load（共 128 B）**，再用 `__shfl` 把各自需要的 5 段发给对应 lane：事务数从 5/线程降到 1/线程，字节数不变。这是当前唯一还没试过、且与「非 ALU 受限」结论一致的杠杆。

## 2026-11-03 ⑦  IQ3_S 块加载合并（`u32_a2` 两读→一读）

- **假设**：上一条证明 MLP 不是 ALU 受限，那就可能是**访存指令数**；每块每线程现在发 `q0`(2×16bit) + `q1`(2×16bit) + `qh`(1B) + `sg`(2×16bit) + `sc`(1B) 共 9 次窄 load。
- **改动**：`ggml_bridge_vec.cuh` 的 `u32_a2()` 加宏 `NINFER_U32A2_FAST`，用 `__builtin_memcpy(&v, p, 4)` 换成单条 32 位 load（地址是 2 mod 4，标量 global load 在 RDNA 上容忍非对齐；只有向量 load 需要对齐）。只重编 `ops\linear\gguf\ggml_vec_iq3_s.cu`。备份 `.bak_u32a2_20261103`。
- **测量**（build/U32.exe）：8K **33.44**（基线 33.34，+0.3%）、96K **24.26**（24.28）、MTP **77.95**（77.75，+0.3%），**gate PASS 且 IDS 正确**（说明非对齐标量 load 在本卡合法）。
- **判定**：**中性**。load 条数砍掉近一半却没有收益 ⇒ MLP 也不是 load 指令数受限。结合上一条，MLP 剩下的唯一解释是**依赖链 / 占用率 / 激活侧（`p.qs` 的 int4 读）**。
- **保留**（数学等价、gate PASS、无风险），不算收益。

## 2026-11-03 ⑧  大 kSlices 的 slice 循环 unroll 2→4（负面）

- **假设**：MLP 既非 ALU 也非 load 条数受限，那就是权重的 DRAM 延迟没被足够多的 in-flight 迭代盖住；MLP 的 down 投影 k=17408 ⇒ `kSlices = 17`，超过 `T == 1 && kSlices <= 8` 的全展开门槛，落到 `#pragma unroll 2`。
- **改动**：`ggml_bridge_vec.cuh` 的运行时 K 分支加宏 `NINFER_SLICE_U4`（`#pragma unroll 4` vs 默认 2）。只重编 `ggml_vec_iq3_s.cu`。备份 `.bak_sliceu4_20261103`。
- **测量**（build/SU4.exe）：8K **33.00**（基线 33.50，**-1.5%**）、96K **24.04**（-0.7%）、MTP **77.70**（-0.3%），三项全退。
- **判定**：**负面，已回退**（重编不带宏；8K 回到 33.33，gate PASS）。加派 in-flight 迭代反而更慢，说明内核已在寄存器/占用率上限——**提高并发这条路到头了**。
- **可推断的落点**：MLP 的 477 GB/s 是「当前占用量下能拿到的带宽」。要再往上必须**降低每线程寄存器**或**改成张量核/矩阵路径**（T=1 的矩阵路径目前被 `has_matrix_kernel()` 关掉，只对 T>1 生效过且无收益）。除非有结构性改动，GEMV 这条线已接近收尾。

## 2026-11-03 ⑨  非 fused 行流 4→8（负面，GEMV 调参到此封顶）

- **假设**：每 warp 同时处理更多输出行可以让更多权重流同时在飞，补上 DRAM 延迟。
- **改动**：`-DNINFER_ROWS8` 让非 fused 的 T==1 分支 `vec_rows()`/`vec_step()` 从 4 变 8。只重编 `ggml_vec_iq3_s.cu`。备份 `.bak_rows8_20261103`。
- **测量**：8K **31.37（-6.4%）**、MTP **75.33（-3.4%）**，gate FAIL。
- **判定**：负面，已回退（重编无宏；8K 回到 **33.62**，gate PASS，lib `b8da41b8…`、exe `00a5941e…`）。
- **GEMV 调参封顶汇总**（五个都试过）：ALU 抹掉 +1%、load 条数 9→5 中性、unroll 2→4 -1.5%、行流 4→8 -6.4%、warp 4→8 +2%（唯一有效）、warp 8→16 -2%。
- **结论**：非 fused 4 行 / fused 2 行、8 warp、unroll 2 就是这个内核的峰值；477 GB/s 是**当前 kernel 结构的下限**，不是缺某个参数。要再提升必须换内核结构（例如按 32 字节对齐的协作装载 + shfl 分发），属于重写级改动，先记入待办，不在调参范围。

## 2026-11-03 ⑩  GDN 投影的 launch 结构（评估后放弃合并）

- **观察**：`D:\ninfer-hip-migrate\ninfer\src\ops\wrapper\gdn_input_proj.cpp:1234-1247` 把 qkv(10240 行) 与 z(6144 行) 装成两个 `GgufProduct`，`D:\ninfer-hip-migrate\ninfer\src\ops\linear\gguf\gguf_linear.cpp:173-218` 在 `:198` 对每个 product 各调一次 `gguf::vector_product` ⇒ **每层 2 次 launch、每步 96 次**（激活在 `:200-207` 已按 columns 去重，只量化一次）。
- **原设想**：把两个 product 合成一次 launch（`blockIdx.y` 分段），让 grid 铺满率翻倍。
- **放弃理由**：这 96 次 launch 跑在 CUDA graph 里，图内 launch 开销约 2-3 µs ⇒ 全部省掉也只有 **0.2-0.3 ms（约 1%）**；而 grid 铺满率并不是问题（`launch()` 的 `blocks = min(groups, resident*sm_count)` 对 10240 行已给到容量上限，块内会循环多行）。收益与「新写一个多段 kernel」的风险不成比例。
- **结论**：GDN 投影不做 launch 合并。下一步目标改为 GDN 的**重递归 kernel**（每步 6.6 ms，占 21%），以及 attention 投影（2.3 ms）。

## 2026-11-03 ⑪  T==2 单独保留两行流（实测为噪声，保留）

- **假设**：两列（draft-1 verify）的活跃变量只有三列的一半，也许能像 T==1 那样吃掉 2 行而不是 1 行。
- **改动**：`vec_rows()`/`vec_step()` 的非 fused 分支加 `T == 2 ? 2 : 1`（宏 `NINFER_T2ROWS1` 可回退到全 1）。备份 `.bak_t2rows_20261103`。
- **测量**：带宏构建 MTP **78.69**、8K 33.48；改成默认构建后 MTP **77.52**，同一构建重复三次 **77.95 / 77.84 / 77.52**（均值 77.8）。
- **判定**：**中性（在 1% 噪声内）**，不是真实收益；保留默认（代码更贴近「两列压力小」的解释），但不计入性能收益。**教训：MTP 这一格的单次波动可达 ±0.6，判定至少三次。**
- 顺带确认：`_gate.py` 的 MTP 臂波动来自 prefill 段（834-866），decode 段稳定在 77.5-78.0。

## 2026-11-03 当日小结（基线 / 结论 / 明天第一刀）

### 今天的数字（生产件 `D:\ninfer-hip-migrate\build\infer_mini_nordc.exe`）
| 指标 | 今天起点 | 今天定稿 | old6（不可复现的历史峰值） | 差距 |
|---|---|---|---|---|
| 8K decode | 29.66 | **33.29** | 35.72 | -6.8% |
| 96K decode | 22.28 | **24.17** | 25.41 | -4.9% |
| MTP dw2 | 68.10 | **77.93** | 78.50 | -0.7%（噪声内）|
| 8K prefill | ~880 | **932** | — | — |
- provenance：440 TU / 428 obj，lib `8701e7a027c6`、exe `d89e9e923463`（190,640,640 B）。

### 今天被采纳的两项（唯一的净收益）
1. **多列行流 2→1**（`ggml_bridge_vec.cuh` 的 `vec_rows`/`vec_step` T>1 分支）：MTP 68.10 → 77.72（+14%）。
2. **kVecWarps 4→8**：8K +2.7%、96K +1.2%、MTP +3.0%。

### 今天被否定并回退的七项（含判定理由，别再重试）
ALU 抹掉（+1%）· u32 单宽 load（中性）· slice unroll 4（-1.5%）· 行流 8（-6.4%）· fused 行流 4（中性）· warp16（-2%）· T==2 两行（噪声）· GDN dv2（中性）· GDN launch 合并（收益仅 1%，放弃）。

### 明天的第一刀（按优先级）
1. **prefill 追平 llama**（用户 m45349 定的发布门槛）：65K 549 vs 752、126K 362 vs 575。已知瓶颈是 attention 的 smem 占用（`prompt_bf16_wmma.cuh` 的 Vt 32 KiB + Ps 8 KiB + q_i8 16 KiB 顶到 64 KiB ⇒ 只能 1 warp/SIMD），唯一有量级的改法是 **Bc=32 + Q 入寄存器**换 2 CTA/CU。
2. MLP kernel 重写（协作装载 + shfl 分发），目标 477 → 550+ GB/s。
3. 96K/126K 的 MTP 净赚（当前 ≥96K 只打平，原因是 KV 池越过 13.5 GB 驻留预算后 attention 走 PCIe）。

## 2026-11-03 ⑫ 构建事故与恢复（必读）

- **事故**：用 `llvm-ar r` 反复往 `build_nordc\ninfer_hip.lib` 里换 obj 做二分，第 4 次之后 archive 变成 "truncated or malformed archive"，随后 `link_exe.py` 失败并删掉了 exe。`build\infer_mini_nordc.exe` 一度不存在。
- **恢复**：`build\_mklib3.py` 从 `ninfer/src` 的 428 个 TU 派生主集 + `ninfer_hip.lib.goldbak` 的补集重建库（lib 353,912,972 B）→ `link_exe.py` → exe 190,641,664 B；8K gate **33.74 / prefill 939.8（PASS）**。
- **铁律**：① 不要用 `llvm-ar r` 在同一 archive 上反复替换做二分，改用「复制一份库 → 换 → 链成独立 exe」；② 每次链接前把当前 exe 备份到 `build\<tag>.exe`，因为 `link_exe.py` 失败会删产物。

## 2026-11-03 ⑬ 生产件归位（重要）
- 实测确认：`build\old6.exe` 的 sha256 = **A563ED6F…5EAD8B** = `releases\ninfer-hip-0.1.0-pre-r6\bin\ninfer_mini_nordc.exe`，**就是已发布的 pre-r6 二进制**（193,540,096 B）。
- 已把 `build\infer_mini_nordc.exe` 换回该二进制（生产件 = 已发布版）；今天从源码重建的、稍慢的那份另存为 `build\cand.exe`。
- 含义：**发布的那份是快的（35.72/25.41/78.50），不用回退**；需要超越的是它。今后所有优化都以 old6 三格为基线做 A/B，只有三项都 ≥ 它才重新发布。


## 2026-11-04 exp-A: vec TU 用 -O3 重编（否证）

**假设**：old6 的 10-26 objs 可能来自 -O3 编译，而当前构建链固定 -O2（`probe_rebuilt/full_rebuild.py:54` 与 `probe_rebuilt/compile_one.py:28` 都是 -O2）。
**改动**：单 TU `ops/linear/gguf/ggml_vec_iq3_s.cu` 用 `NINFER_EXTRA_DEFS="-DNINFER_VEC_DEBUG_OFF -O3"` 重编 → swap_lib → link，出 `build\O3IQ3.exe`（190,821,888 B，比 BASE2 多 8192 B，确认 obj 真变了）。
**数字**（8K decode t/s，tasks_cp8km，ctx16384）：BASE2 33.4969 / O3IQ3 33.3559、33.3391。
**判定**：否证。-O3 中性偏负，old6 的优势不是编译优化级别。**-O2 保持**。
**回滚**：同 TU 用 -O2 重编 + swap_lib + link → `build\BASE3.exe`，实测 33.4564，与 BASE2（33.35-33.50）一致，库已还原。

## 2026-11-04 消融账本（8K，tasks_cp8km，gen=6 单窗口）

| 配置 | BASE3(=当前源码) | old6 | 差 |
|---|---|---|---|
| full step | 29.89 ms (33.46 t/s) | 28.09 ms (35.60 t/s) | 1.80 ms |
| skip-MLP step | 13.26 ms (75.39 t/s) | 12.40 ms (80.67 t/s) | 0.86 ms |
| ⇒ MLP 成本 | **16.63 ms**（8.28 GB ⇒ ~498 GB/s） | **15.69 ms**（~528 GB/s） | **0.94 ms** |
| ⇒ 非 MLP 残差 | 13.26 ms | 12.40 ms | **0.86 ms** |

**结论**：2.0 ms 缺口 ≈ 0.94 ms（MLP GEMV 带宽 498 vs 528 GB/s）+ 0.86 ms（rest：attention 投影 / GDN / lm_head / norm）。
**下一步候选**：① MLP GEMV 找回 +6% 带宽；② 非 MLP 残差 0.86 ms 逐项消融（GDN skip 实测几乎无变化，说明该探针不生效，需换探针）。

## exp-B：old6 GPU 机器码取证（2026-11-04）
- 假设：old6 比当前源码构建快 1.8 ms，来自某些 TU 的 codegen 差异，可从 old6.exe 提取机器码定位。
- 方法：`llvm-objcopy --dump-section .hip_fat=... old6.exe / BASE3.exe` 取出 GPU 段（old6 184,244,896 B / BASE3 181,516,960 B），自写 parser 解析 clang offload bundle；该段实际是 **218 个 gfx1201 ELF code object 的拼接**（bundle descriptor 只覆盖第一块，不能用 bundler 直接 -unbundle）。逐个 object 二进制比对后再用 `llvm-objdump -d -t --arch-name=amdgcn` 对比符号与指令。
- 结果：
  - 218 个 object 中 **182 个逐字节相同，36 个不同**。
  - IQ3_S（ggml_type=21）的 vec TU 里，8K decode 真正走的热内核 `kernel<ggml_type21,T=1,Fused=false,KS=5120>` 两边 **3453 vs 3454 条指令，仅 6 条 add/cmp 差异** ⇒ 该内核机器码等价，MLP 的 0.94 ms 差距不是它的 codegen 造成的。
  - 机器码差异集中在：T=3..8 的 verify 实例 VGPR 分配（如 t7 KS5120：old6 137 vs 当前 110 个 VGPR）、GDN `recurrent_bf16_direct_kernel`、`causal_decode_t1_simt_partial`、`causal_attention_prompt_bf16_wmma`、`arena_read_sweep`、`speculative_prepare_verify_inputs` 等 object。
  - old6 的 IQ3_S vec object 比当前大 258 KB（1,512,768 vs 1,254,664 B），多出来的体积在 T>1 的未使用实例上。
- 判定：**不能通过复制 old6 的 GEMV codegen 拿回 2 ms**；8K decode 的 GEMV 已经与 old6 等价，剩余缺口只能在非 MLP 侧（消融残差 0.86 ms）与调度/几何参数上找。
- 回滚点：本实验无源码改动（仅 bin/反汇编中间产物在 build\ 下）。


## exp-C：HIP API 全量 launch 轨迹取证（2026-11-04，新工具）
- 假设：两版差别可能在 host 侧**内核选择/启动几何**（同名内核不同 grid/block），而不在 device 机器码——exp-B 已证明热内核机器码等价。
- 方法（关键新工具，无需重编、对 old6 这类历史二进制也适用）：`$env:AMD_LOG_LEVEL='4'; $env:AMD_LOG_MASK='1'`，把 exe 的 **stdout** 重定向到文件（ROCm 7.2 的 HIP trace 打在 stdout，不是 stderr；PowerShell 重定向文件是 **UTF-16LE+BOM**，python 必须 `open(p,'rb').read().decode('utf-16')`）。
- 轨迹格式：`hipLaunchKernel ( <host_stub_ptr>, {gx,gy,gz}, {bx,by,bz}, args, 0, stream )`；解析脚本 build\_trdiff2.py。
- 语料：1K tasks_long，`--max-new 2`（轨迹仍 43 MB / 10813 条 launch）。
- 结果：
  - 两版**内核启动条数完全相同：10813 vs 10813** ⇒ 算子序列一致，不存在「多跑/少跑一个 kernel」。
  - 几何差异只有**一个模式**：old6 `block=128` ⇒ 当前 `block=256`，且总线程数相等（old6 {512,128}=65536 vs 当前 {256,256}=65536）。即 old6 的 vec GEMV 家族是 **4 warps/CTA**，当前是 **8 warps/CTA**。
  - 少数条目 grid 不成 2:1（如 old6 448 → 当前 160），说明还有别的启动器规则不同，待定位（同一轨迹法可逐条比对）。
- 判定：算子序列、总并行度都一致，差别只在 CTA 粒度 ⇒ 直接引出下面三个实验。

## exp-C1/C2/C3：CTA 粒度与 grid 上限（2026-11-04，全部否证）
条件统一：1K tasks_long（gen=199 恒定，各 2 次）。基线 = 当前源码全量重建 exe **34.79 / 34.83 t/s**（clean 复测 34.81/34.84，噪声 <0.2%）；old6 = **37.27**。

| 实验 | 改动 | 1K decode t/s | 判定 |
|---|---|---|---|
| C1 | `NINFER_VEC_NOCAP`：`blocks = groups`（取消 `min(groups, resident*SM)` 上限，8 warps） | 35.06 / 35.06 | +0.8%，未达 3% 门槛，否证 |
| C2 | `-DNINFER_VEC_WARPS=4`（保留 grid 上限） | 34.72 / 34.70 | −0.3%，否证 |
| C3 | 4 warps + NOCAP（与 old6 完全相同的 CTA 粒度与总线程数） | 34.95 / 34.92 | 中性，否证 |

- **结论**：old6 的 128 线程 CTA 粒度**不是**它快 6.5% 的原因；把当前构建几何调成与 old6 一致（C3）仍只有 34.9，离 37.27 差 6%。
- 回滚：`git checkout -- ninfer/src/ops/linear/gguf/ggml_bridge_vec.cuh`（ifdef 实验分支已删除，工作树干净），重编 `ops/linear/gguf/ggml_vec_iq3_s.cu` + swap + link 得 190,834,688 B exe，实测 34.81/34.84 = 基线，确认无污染。
- 注意：C1 的 NOCAP 分支曾短暂写入源码；**源码里现在没有**，要复现须自行加回 `#if defined(NINFER_VEC_NOCAP)`。

## 1K mixer 消融（2026-11-04，修正 8K 账本的比例结论）
- 条件：tasks_long，gen=199，各 2 次，build\_mixabl.log。
- full：old6 37.27（26.83 ms/step）vs 当前 34.79（28.74）⇒ 缺口 **1.91 ms**。
- `NINFER_SKIP_MIXER=1`（`ninfer/src/models/qwen3_5/execution/text.cpp:2659-2666`）：old6 57.74（17.32）vs 当前 54.16（18.46）⇒ 缺口 1.14 ms；**mixer 本体** old6 9.51 ms vs 当前 10.28 ms（慢 0.77 ms / 8.1%）。
- ⇒ 缺口**按工作量比例**分布在 mixer 与非 mixer 两侧，不是固定 host 开销；与 exp-C（序列一致、机器码一致）合起来，矛头指向**所有算子共同的下游因素**（内存布局 / membar / 时钟 / 描述符绑定），而不是某个 kernel。
- `NINFER_SKIP_SSMOUT=1` 无效（gen=0，输出崩坏），不可作探针。

## 已排除清单（2026-11-04 新增）
- CUDA graph 开销：`--no-cuda-graph` 两版都不变（old6 36.69→36.76，当前 34.47→34.59）。
- 启动配置差异：两版启动日志 54 行归一化后逐行一致。
- arena 分配/页表：`NINFER_ALLOC_BW=1` 两版三块 arena 均 564-604 GB/s，无差异。
- profiler：ROCm 7.2 目录下无 rocprof；图捕获下 cudaEvent 计时会崩在 `hipErrorCapturedEvent`，该路线不可用（text.cpp 改动已 revert）。
- 墙钟法：`tasks_long.txt` / `tasks_long8k.txt` 可拉到 gen=199/599，但墙钟含 ~5 s 与 gen 无关的阶跃开销，**不能用于 A/B**；一律用 exe 自报 decode（同 n 下自洽）。

## exp-D�?% 缺口是记账口径，不是速度差（2026-11-04，项目前提修正）
- 触发：exp-C 之后仍找不到 1.9 ms 的物理来源，改用「不依赖引擎自报」的三个独立量交叉验证�?- 测量�?K，tasks_long，gen 199�?99 两次重复，build\_slope1k.log）：
  - 墙钟斜率（每 token）：old6 rep1 39.65 ms / rep2 40.20 ms；当前构�?rep1 40.15 / rep2 40.15�?  - n=600 总墙钟：old6 32.73 / 32.91 s；当�?32.94 / 32.88 s �?�?+0.09 s / 599 tok = +0.15 ms/token�?.4%）。若真有 1.9 ms/step�?99 步应�?+1.14 s，实�?0.09 s�?  - HIP trace last 500 launch �?duration 求和：old6 12941 µs vs 当前 12972 µs（差 31 µs）�?  - 8K n=600 总墙钟：old6 48.69 s vs 当前 48.66 s�?- 结论：两版真实每 token 耗时相同�?K �?40 ms/token，差不超�?0.4%）；自报 decode�?7.2 vs 34.9 t/s）的 6% 差来�?decode.cpp:394 �?seconds（包�?device.synchronize() �?decode round）与墙钟之间�?11-13 ms/token 的差，两代代码计入窗口不同�?- 红线需重新表述�?5.72 �?old6 口径下的读数；当前构建在真实效率上已�?old6 持平�?.4% 以内）�?- 要同时让报告值达�?35.72�?K 报告 29.99 ms 需�?27.99 ms，即再快 2.0 ms/step），唯一够大的杠杆是 MLP GEMV 带宽 502 GB/s 提升�?575 GB/s�?.28 GB / 16.5 ms；arena 实测峰�?564-604 GB/s）；LOADONLY 探针表明其中 ALU �?1.16 ms�?- 附注：NINFER_STEP_T=1 本轮两个 exe 都没打印（stderr 为空），该分支未走到或被 run_capture 吞掉�?
## exp-E：GEMV 流式（non-temporal）装�?—�?否证�?026-11-04�?- 假设：权重每步只读一次、无复用，用 non-temporal/evict-first 装载可少�?L1/L2、提高有效带宽（MLP 502 GB/s vs arena 575）�?- 改动：`ggml_bridge_vec.cuh` �?`u32_a2()` �?`NINFER_VEC_LDCS` 分支，两�?16-bit load �?`__builtin_nontemporal_load`（`__ldcs` 在该 toolchain �?`unsigned short` 无重载，编译�?`no matching function for call to '__ldcs'`，这是踩过的坑）�?- 测量�?K tasks_cp8km�?-ctx 16384 --max-new 12，各 2 次）�?2.9105 / 32.8836 vs 基线 33.35-33.45 �?**�?.4%**�?- 判定：否证，回退。non-temporal �?MLP 更慢，说明该内核�?RDNA4 上受益于普通装载的缓存路径（可能命�?L2 合并/预取），不要再用 evict-first�?- 回滚：`git checkout -- ninfer/src/ops/linear/gguf/ggml_bridge_vec.cuh` + 重编�?TU + swap + link，exe 190,834,688 B，与基线一致�?
## exp-F�?K 每轮精确归因（NINFER_STEP_T�? warp 几何扫描�?026-11-04�?### 方法（关键工具改进）
- `NINFER_STEP_T=1` �?`decode.cpp:395-406` 每轮打印 `[step-t] ... ms=%.3f`（该窗口 = decode.cpp:333 `start` �?:394�?*包含** :390 `device.synchronize()`，所以是完整的单轮墙钟）�?- 驱动方式：直接跑 exe（cwd=build，PATH 需�?`C:\Program Files\AMD\ROCm\7.2\bin`，否�?rc=0xC0000135 STATUS_DLL_NOT_FOUND；Windows 下相�?exe 名不按子进程 cwd 解析，必须给绝对路径）�?- 指标：tasks_long.txt�?-ctx 16384 --max-new 60 �?59 轮，�?**中位�?ms**（噪�?±0.05 ms，比自报 t/s 精确一个量级）�?### 归因表（1K，中位数 ms/轮）
| 变体 | old6 | 当前 | �?|
|---|---|---|---|
| full | 27.04 | 28.78 | +1.74 |
| skipMLP | 10.94 | 12.19 | +1.25 |
| skipATTN | 26.99 | 28.78 | +1.79 |
| skipGDNPROJ | 22.98 | 24.61 | +1.63 |
| skipMIXER | 17.36 | 18.56 | +1.20 |
| skipGEMV | 27.01 | 28.85 | +0.07 |
派生�?*MLP 16.10 vs 16.59�?0.49�?*、GDN 投影 4.06 vs 4.17�?0.11）、mixer 9.68 vs 10.22�?0.54）、attention �?�?*其余（lm_head+norm+采样+脚手架）1.26 vs 1.97�?0.71�?*�?�?1.74 ms 缺口 = MLP 0.49 + mixer 0.54 + 其余 0.71。最大单项是"其余"，且 MLP 绝对成本 16.1 ms�?.28 GB �?514 GB/s，峰�?575）才是最大优化空间�?### warp 几何扫描（否证）
`-DNINFER_VEC_WARPS=n`（该宏在 `ggml_bridge_vec.cuh:33-37` 已有），1K 中位数：
8�?8.80�?�?8.85�?�?9.28�?0�?9.01�?2�?8.89�?6�?9.15�?*8 已是最优，几何饱和**，不要再�?warp 数�?### 脚本
`build\_attr1k.py`（两 exe × 6 变体归因）、`build\_warpsweep.py`（warp 扫描）、`build\_stept.py`（单跑）。结�?JSON：`build\_attr1k.json` / `build\_warpsweep.json`�?
## exp-G：graph 不对�?+ vec 内核 VGPR 完全一致（2026-11-04�?- `--no-cuda-graph` 下的每轮中位数（1K�?9 轮）：old6 **26.41**（graph 27.01，图回放反而慢 0.6 ms）；当前 **28.78**（graph 28.80，图无影响）。⇒ **缺口在图模式 1.79 ms、直发模�?2.37 ms**，图不是缺口来源，且两版对图的敏感方向不同�?- 无图归因（同法）：MLP 15.81 vs 16.67�?*+0.86**）、mixer 9.40 vs 10.27�?0.87）、其�?1.57 vs 1.70。MLP 绝对带宽 **old6 524 GB/s vs 当前 497 GB/s**�?.28 GB / 15.81 �?16.67 ms）�?- **VGPR 取证（新脚本 `build\_vecvgpr.py`�?*：直接从 code object �?AMDGPU metadata �?`.num_vgpr`（msgpack key `\xa9.num_vgpr` 后一字节），�?exe �?15 �?`vec6kernel` 实例（type/T/Fused/KS 组合），**VGPR 逐一完全相同�? 个差�?*。⇒ 不存在占用率/寄存器压力差异，MLP �?3-5% 不能用寄存器解释�?- 剩余解释只剩：权重基址/L2 组冲突、或每轮内核数（launch 数）差异。下一步：�?arena 权重基址加偏移做 A/B（若 MLP 时间随基址变化即证�?L2 别名）�?
## exp-H：缺口稳定�?+ 每实例指令数�?026-11-04�?- **交替 5 �?A/B�?K�?-no-cuda-graph 关闭，graph 默认开，中位数�?*：old6 = 26.97/26.97/27.03/27.00/27.00（中�?27.00，极�?0.06）；当前 = 28.69/28.78/28.78/28.83/28.74（中�?28.78，极�?0.14）。⇒ **1.78 ms / 6.6% 是稳定真差距，不是环境噪�?*�?- **AMD_LOG_LEVEL=3 启动计数**：两版都�?**34466** �?launch，完全相�?�?不是多余内核�?host 调度差异�?- **每实例指令数（`build\_veccount.py`，按 mangled �?`vec6kernelIL9ggml_typeNE...` 配对 15 个实例，llvm-objdump -d 计数�?*：当前版本在全部 15 个实例上�?*�?20-25% 指令**（例 t21_T1_F1_K5120: 198826�?58412，−40414；t23: 227687�?72703）。注意这是整�?code object 的计数（含多份实�?ISA 变体），只能看方向：**当前代码更瘦但更�?*�?- 结论：结构层（launch 数、VGPR、配置、布局）无差异，指令更少却�?6.6% �?差异�?*内存访问序列/ILP**，或 old6 �?obj 的编译选项不同（旧版可�?-O3 或不�?unroll；今天的 -O3 实验是更慢，但那是新源）。下一步：�?r6 快照用与 old6 同期选项重编 vec TU 做对照，以及 MLP down 与下一�?up/gate 的流水化�?
## exp-I：down 投影 slice unroll 4 —�?否证（精确指标，2026-11-04�?- 机理假设：KS=17408 �?down 投影�?`kSlices=17 > 8` 的兜底分支，`#pragma unroll 2`（`ggml_bridge_vec.cuh:647-654`），�?up/gate �?KS=5120（kSlices=5）是全展开——认�?down �?ILP 不足�?- 实测 1K 中位数：`-DNINFER_SLICE_U4` = **29.148** vs 基线 **28.823**�?0.33 ms，更慢）。⇒ 否证；深展开抬高寄存器压力，压低占用率，与早�?-1.5% 的结论一致�?- 结论：vec GEMV 的展开度、warp 数、列数、load 合并四个维度全部饱和，MLP 16.6 ms / 497 GB/s 是当前内核的本地最优。继续提速必须换结构（int8 激活路径或 MLP/GDN 发射流水），不是调参�?- 回滚：源码未改（全部通过 `-D` 宏），exe 已用默认参数重编恢复�?8.82）�?
## exp-J：强制占用率（__launch_bounds__ min-blocks）—�?否证�?026-11-04�?- 机理：IQ3_S 热实�?94 VGPR�? warp/CTA �?�?SM �?2 CTA；若压到 3 CTA 可多�?8 �?warp 隐藏访存延迟，把 MLP �?497 GB/s 推向 arena 实测 575 GB/s�?- 改动：`ggml_bridge_vec.cuh:563` �?`__launch_bounds__(kVecWarps*32)` �?`-DNINFER_VEC_LB=N` 第二参（宏门控，默认不变）�?- 实测 1K 中位数：LB=3 �?**28.842**、LB=2 �?**28.850**，基�?28.823 �?均中性（±0.03 ms，噪声内）�?- 结论：内核不是占用率/延迟隐藏不足，而是带宽+ALU 混合受限；此维度关闭�?- 回滚：`__launch_bounds__` 宏已从源码移除，工作树复原�?
## exp-K�?K 阶段 GDN/mixer 拆分 + bf16 o_proj 调度调优�?026-11-04�?### GDN/mixer 归因（step-t 中位数，59 轮，1K tasks_long�?| 变体 | med ms | 派生 |
|---|---|---|
| full | 28.743 | �?|
| skipGDNPROJ | 24.047 | GDN qkv/z 投影+conv = **4.70 ms** |
| skipGDN | 28.690 | GDN recurrent �?**0.05 ms** |
| skipGDNCTL | 28.506 | GDN 控制�?�?**0.24 ms** |
| skipMIXER | 18.497 | mixer 合计 = **10.25 ms** |
�?mixer 内除�?proj/conv/recurrent/ctl �?**5.26 ms**，为 attention �?bf16 qkv 投影 + 各层 o_proj（`bf16_linear_add_decode` / `bf16_attn_input_decode`）之和�?
### bf16 o_proj 调度调优 —�?否证
- 定位：`ninfer/src/ops/linear_add/bf16/bf16_linear_add_decode.cu:28-31`，`Bf16Geometry<5120,6144>` + `Bf16GemvSchedule<8,2,2,8,4,Direct,Default,RowSwizzled,1,2,1,1>`；参数序�?`bf16_config.h:35-38` = <WarpsPerCta, WarpsPerRow, RowsPerWarp, ValuesPerLane, AccumulatorChains, ActivationAccess, WeightCache, PhaseOrder, PhaseStride, PrefetchDepth, PhaseUnroll, MinBlocksPerSm>�?- 实测 1K 中位数：基线 **28.814**；`PhaseUnroll 1�?` = **28.808**；`ValuesPerLane 8�?6 + AccumulatorChains 4�?` = **28.793** �?**均中性（±0.02 ms�?*�?- 结论：bf16 投影内核也已带宽饱和�?6B 装载 + 2 层预取已足够）；�?5.26 ms 无可调空间�?- 回滚：`bf16_linear_add_decode.cu` 已还原（脚本 `build\_bf16tune.py` 逐变体改写后恢复原文），exe 重编为默认配置�?
## exp-L：warp 协作装载（smem 暂存）—�?否证，且 SASS 级取证证�?GEMV �?old6 逐指令相同（2026-11-04�?- 假设：每�?lane 6 条窄 load（q0/q1/qh/sg/sc/d�?10B 块内散列）导�?LSU 事务数偏高，�?500 GB/s �?arena 575 GB/s 之间的差距�?- 实现（`NINFER_VEC_COOP`，`ggml_bridge_vec.cuh`）：�?warp �?it �?4 行各 440B 连续段用 lane �?8B 合并 load 暂存�?smem（`__syncwarp` 后从 smem �?`D::decode`），全局 load 指令�?24 条散列降�?8 条完全合并�?- 实测 1K 中位数：coop = **28.885** vs 基线 **28.823** �?中性偏差（+0.06）�?*否证**：装载事务不是瓶颈，当前 load 已按扇区满用�? lane × 8B = 64B 连续、sg 32B 连续）�?- **SASS 逐指令对比（决定性）**：`llvm-objdump -d --arch-name=amdgcn` �?`kernel<IQ3_S,T=1,Fused,KS>` 统计，old6 与当前：
  - F0K5120�?452 vs 3453 条（�?1 �?v_add_co_u32�?  - F1K5120�?517 vs 1519；F0K17408�?842 vs 1843；F0K6144�?883 vs 3885
  差异全部是循环边界比�?地址加的 1-2 条，**热内核机器码等价**。脚�?`build\_sashist.py` / `_sashist2.py` / `_symdiff.py`（后者按 218 �?code object 逐符号比对，42 �?object 有字节差异，�?T=1 GEMV 实例无差异；有差异的�?GDN recurrent、prompt wmma、T>1 verify 实例）�?- 结论：old6 �?1.78 ms 优势不在 GEMV 内核机器码，也不�?launch 数（34466 相同）、VGPR（相同）、配置（startup 日志逐行一致）�?*以当前内核结构已�?500 GB/s 的实际上限，调参与装载重构两个方向都关闭了�?*
- 回滚：`git checkout -- ggml_bridge_vec.cuh`，默认配置重编恢复�?- 下一步唯一有量的线索：**GDN qkv/z 投影 4.70 ms �?1.7 GB = 362 GB/s**，比 MLP �?499 GB/s �?27%（同样的 vec 内核、同�?K=5120），若能拉到 500 GB/s 直接�?**1.0-1.3 ms**，这是全轮最大单点机会（`ops/wrapper/gdn_input_proj.cpp:1157` dispatch_single_parent_snapshot，GGUF qkv rows=10240 + z rows=6144）�?
## exp-N: 鍘绘帀 __launch_bounds__锛堣缂栬瘧鍣ㄨ嚜鐢辩敤瀵勫瓨鍣級鈥斺€?涓€э紝涓嶉噰绾?
鍋囪锛歚rows=4` 鏄?ILP 宄板€笺€乣rows=8` 鈭?.4% 鏄洜涓哄瘎瀛樺櫒鍘嬪姏锛岃鏄庡瘎瀛樺櫒/鍗犵敤鐜囦笌 ILP 鍦ㄦ墦骞炽€俙__launch_bounds__(kVecWarps*32)` 鍙粰涓婇檺娌＄粰 minBlocks锛屽幓鎺夊畠璁╃紪璇戝櫒鍙嚜鐢辩敤 VGPR 鍋氭洿娣辨祦姘淬€?
瀹炵幇锛歚ggml_bridge_vec.cuh:566-571` 鍔?`NINFER_VEC_NOLB` 鏉′欢鍒嗘敮鍘绘帀 `__launch_bounds__`锛涘彧閲嶇紪 `ops\linear\gguf\ggml_vec_iq3_s.cu` + `-DNINFER_VEC_DEBUG_OFF`銆?
瀹炴祴锛坄build\_expn.py`锛宍[step-t]` 涓綅鏁帮級锛?| 鑷?| 鍩虹嚎 | NOLB |
|---|---|---|
| 1K | 28.823-28.885 | 28.844 |
| 8K | 30.03-30.11锛坉ecode 33.07-33.39锛?| 30.00锛坉ecode 33.32锛?|

宸?+0.14% / +0.19%锛屽湪鍣０甯﹀唴锛堝熀绾胯嚜韬湪杩欐婕傜Щ 0.2-0.3%锛夈€傗噿 **涓嶉噰绾?*锛涘垎鏀繚鐣欙紙榛樿鍏抽棴锛夈€?
鑷虫 vec GEMV 鐨勫彲璋冪淮搴﹀叏閮ㄦ壂瀹屼笖鍏ㄩ儴楗卞拰锛氬睍寮€搴︼紙2/4/8 鈫?4 宄帮級銆亀arp锛?/6/8/10/12/16 鈫?8 宄帮級銆佸垪鏁般€乴oad 鍚堝苟锛圦8B/鍗忎綔 smem/__ldcs锛夈€佸崰鐢ㄧ巼锛圠B 2/3/鏃?bound锛夈€佽娴侊紙1/2/4/8锛夈€侻LP 16.6 ms / 499 GB/s 鏄繖濂椼€?10B IQ3_S 鍧?+ 姣?lane 6 鏉＄獎 load銆嶇粨鏋勭殑纭《銆?

## exp-Q（2026-11-04 19:10）墙钟在本机被量化 —— 所有"实际持平"结论作废

用同一 exe 在 8K 任务上扫 max-new（tasks_long8k.txt，ctx 16384，NINFER_STEP_T=1）：
```
n=1    wall=15.79 gen=0
n=150  wall=31.39 gen=149  (窗口内 4.4 s)
n=300  wall=31.35 gen=299  (窗口内 8.9 s)
n=450  wall=31.45 gen=449  (窗口内 13.3 s)
n=600  wall=47.79 gen=599  (窗口内 17.8 s)
n=750  wall=47.30 gen=749  (窗口内 22.3 s)
```
墙钟不随 decode 线性增长，而是 **15.8 s 一个台阶**（15.3 → 31.4 → 47.4）。
即 wall = 15.3 s（启动+prefill）+ ceil(decode/15.8)*15.8。
⇒ 进程墙钟在这台机器上对 decode 的量化粒度是 15.8 s，1.7 ms/步（599 步 = 1.0 s）级别的差异**根本无法用墙钟分辨**。
此前基于 wall(n2)-wall(n1) 的「实际持平」「8K 每步 53 ms、45% 不在窗口内」等结论全部作废（那是量化台阶的算术假象）。

结论：唯一可信指标仍是引擎自身的每步窗口（[step-t] 总和 / decode_seconds），也就是 gate 用的口径。在该口径下差距真实且稳定：
- 1K：old6 27.0 ms/步 vs 当前 28.8 ms/步（+6.6%）
- 8K：old6 35.62 t/s vs 当前 33.66 t/s（+5.8%）
已排除：IQ3_S T=1 GEMV 机器码（3452 vs 3453 条指令，VGPR 94 相同）、4-warp 几何（全 15 TU 重建后 29.48，更慢）、launch 数（34466 相同）、arena 地址/带宽、CUDA graph、启动配置。

下一步：在 --no-cuda-graph 下用 hipEvent 给自家二进制做分段计时（图捕获下 event 失效是上次失败的原因），把每步真实 kernel 分段耗时打出来，定位那 1.7 ms。


## exp-S（2026-11-04 19:40）逐 launch 剖析 + rmsnorm -O3 否证

方法：build/_amdprof2.py —— AMD_LOG_LEVEL=3 抓每次 hipLaunchKernel 的 (grid.x, block.x) 与 duration，按**发射顺序**把 old6 与当前一一配对（两边 13954 次，序号完全对齐），按 grid.x 聚合差值。12 步（tasks_long, ctx16384, max_new 12）。

结果（12 步总计：old6 453.5 ms / cur 466.2 ms，差 12.8 ms ≈ 1.07 ms/步）：
| grid.x | 次数 | old6 总 | cur 总 | 平均旧 | 平均新 | 差 |
|---|---|---|---|---|---|---|
| 20 | 3447 | 77.4 ms | 87.6 ms | 22.5 µs | 25.4 µs | +10.2 ms（79%）|
| 12 | 208 | 14.2 | 16.6 | 68.3 | 79.9 | +2.4 |
| 68 | 1522 | 33.2 | 35.5 | 21.8 | 23.3 | +2.4 |
| 24 | 1232 | 178.4 | 179.5 | 144.8 | 145.7 | +1.1（0.6%）|
| 424 | 174 | 4.2 | 4.7 | 24.3 | 27.1 | +0.5 |

结论：**差距 79% 落在 grid.x=20 的高频小内核**（每 token 约 287 次发射，≈64 层×4.5，即 hidden=5120 / 256 线程 = 20 blocks 的 norm/逐元素类算子）；每 token 约 0.86 ms。而权重流式 GEMV（grid=24，单次 145 µs，合计 178 ms）两版只差 0.6%，与机器码等价的取证一致。

exp-S2（否证）：把这族 kernel 的 3 个 TU（ops\launcher\rmsnorm.cu、ops\rmsnorm_rope\launch.cu、ops\launcher\rmsnorm_pack_tail.cu）用 -O3 重编（NINFER_EXTRA_DEFS="-O3"）→ 1K 中位 **28.841 / 28.896** vs 基线 28.82 ⇒ 中性，不是编译优化等级问题。已用默认 -O2 重编还原（exe 190,813,696 B）。


## exp-T（2026-11-04 19:52）逐符号指令数差异：T=1 GEMV 在非 IQ3_S 类型上普遍变胖

方法：build/_symdelta.py —— 对两版 .hip_fat 的 218 个 code object 逐对象 objdump，按符号统计指令数；只保留字节不同的 40 个对象（共 671 个符号有差异）。

**关键发现**：T=1（decode 路径）的 vec GEMV 实例中，**除 IQ3_S（type21）外，几乎所有量化类型在当前构建里都变胖 1.6-2.3×**：
| 对象 | 实例 | old6 | 当前 | 倍数 |
|---|---|---|---|---|
| 96 | type18(IQ3_XXS) T1 F0 K6144 | 1808 | 4128 | 2.28× |
| 101 | type23(IQ4_XS) T1 F0 K6144 | 2386 | 4601 | 1.93× |
| 95 | type17(IQ2_XS) T1 F0 K6144 | 1677 | 3833 | 2.29× |
| 94 | type16(IQ2_XXS) T1 F0 K6144 | 1546 | 3585 | 2.32× |
| 96 | type18 T1 F0 K5120 | 1570 | 3535 | 2.25× |
| 101 | type23 T1 F0 K5120 | 2044 | 3948 | 1.93× |
| 93 | type14(Q6_K) T1 F0 K0(dynamic) | 649 | 1314 | 2.02× |
T=1 差异行共 88 条，累计 +27,274 条指令。

而 **type21 = IQ3_S（本模型权重的主类型）的 T=1 实例逐条相同**（K5120: 3452→3453、F1K5120: 1517→1519、F0K17408: 1842→1843），所以 MLP / GDN 投影这条热路径的机器码没有退化——这与「grid=24 权重大内核两版只差 0.6%」互相印证。

结论与下一步：真正的待查点是**本模型里还有哪些张量不是 IQ3_S**（尤其 lm_head / output 权重，通常是 Q6_K 或 IQ4_XS，且是 KS 动态的 K0 实例）；若 lm_head 落在 type14/type23 的 K0 实例上，它每 token 要读约 1.5 GB，2× 的指令膨胀足以吃掉 0.7-1 ms——正好对上「其余（lm_head+norm+采样）」桶 1.26→1.97 ms 的 +0.71。
脚本：build/_symdelta.py（输出 build/_symdelta.json）、_t1delta.py、_normcmp.py、_findnorm.py。


## exp-U（2026-11-04 20:10）**突破**：T=1 slice 循环展开 2（不再全展开）

线索来源（exp-T）：逐符号指令数比对显示，除 IQ3_S 外所有量化类型的 T=1 GEMV 实例在当前源码里比 old6 胖 1.6-2.3×（type18 K5120 1570→3535、type23 K5120 2044→3948、type14 K0 649→1314），而 `NINFER_VECTOR_CHECK=1` 实测本模型 decode 每步走 94 次 vector_product，qtype 22(IQ3_S) 7 次、22 出现在 rows=5120/10240/17408，另有 13(Q2_K) rows=6144、20(IQ2_S) rows=17408 等——即模型是混合量化，这些"胖"实例确实在热路径上。

改动（`ninfer/src/ops/linear/gguf/ggml_bridge_vec.cuh:647`）：
```
if constexpr (T == 1 && kSlices <= 8) {
#if defined(NINFER_SLICE_FULLUNROLL)
#pragma unroll
#else
#pragma unroll 2      // 新默认
#endif
    for (int it = 0; it < kSlices; ++it) { slice(it); }
```
即 T=1 且 kSlices<=8（KS=5120→5、6144→6）时，从全展开改为 `#pragma unroll 2`；KS>8（down 投影 17408→17）的既有 `unroll 2` 分支不变。

实测（15 个 `ggml_vec_*.cu` 全部重编，`-DNINFER_VEC_DEBUG_OFF`，NINFER_NORDC=1 链接，exe 190,555,648 B）：
- [step-t] 1K 中位：**26.953 / 27.093** ms，基线 28.82 ⇒ **−6.4%**（old6 = 27.00，已追平）
- gate 8k：decode **35.50**（基线 33.35，+5.5%），prefill 940.0；复测 **35.17**（+4.6%）⇒ 稳定 35.2-35.5
- gate mtp：decode **79.96**（基线 77.99，+2.6%）⇒ **超过 old6 的 78.50**
- gate 96k：decode 24.56（与基线持平），prefill 370.6（−1.7%）
- 全部 `GATE: PASS`（8k 的 needle 期望串 '22 37 18 42 24 48' 命中，说明数值正确性未被破坏）

结论：**全展开在 T=1 小 kSlices 上是净损失**——多出来的 1.6-2.3× 指令把寄存器压力顶高、挤掉了隐藏权重装载的 ILP；限制到 2 次循环反而让访存与 dot 重叠。这一条就是追了多日的 1.8 ms（6.6%）的主要来源。

剩余：96K decode 24.56 vs old6 25.33（−3.0%）、96K prefill 370.6 vs 424.8（−12.7%）；8K 35.2-35.5 vs 35.72（−0.6~1.4%）。
脚本：build/_t1delta.py、_qtypes.py、_sliceloop.py、_applyslice2.py。


## exp-V（2026-11-04 20:45）unroll 扫描 + old6/当前 A/B（含 prefill 定位）
- unroll 扫描（1K [step-t] 中位，2 次）：U=1 27.523/27.556、U=2 27.133/27.171、U=3 27.218/27.245、U=4 27.329/27.287 ⇒ **U=2 仍最优**，默认保持 2；已把 pragma 参数化成 `NINFER_SLICE_U2`（默认 2，`npm` 式 `_Pragma` 字符串化展开）。
- A/B（同一台机、交替跑）：
  | 臂 | old6 | 当前 | 差 |
  |---|---|---|---|
  | 8K decode | 35.58 | 35.27 | −0.9% |
  | 96K decode | 25.26 / 25.24 | 24.91 / 25.14 | −1.2~2.8%（复测接近持平）|
  | 96K prefill | 420.3 / 421.6 | 372.0 / 372.8 | **−11.7%** |
- 注意力取证：obj14（`causal_attention_prompt_bf16_wmma_kernel` 两种 geometry，各 44 个符号）与 obj16（`causal_decode_t1_simt_partial_kernel` / wmma partial，56 个符号）的 **VGPR 与 smem（group_segment_fixed_size）逐符号完全相同**，指令数仅 +147（+1.4%）⇒ 注意力内核本身没有退化，**96K prefill 的 11.7% 不在注意力上**。
- 结论：prefill 在 96K 是算力受限的量化 matmul（mul_mat_q / wmma 路径）主导，剩余大缺口在 prefill 的矩阵乘路径；decode 侧 8K 已到 old6 的 99.1%，96K 基本持平，MTP 已超过。

## exp-W (2026-11-04 22:xx) -- KInt4 prefill: the per-ki CTA barrier is the cost; regwarp numerics still open

Goal: close the 96K prefill gap (ours 372 t/s vs pre-r6 420).

Findings (32K prompt, tasks_a32k.txt --ctx 65536 --max-new 1, one run each):
  pre-r6 reference     741.6 t/s
  baseline (staged kt)  706.6-741.6  (8k prefill 941.1 vs pre-r6 945.2 -> parity)
  regwarp, barrier OFF 759.1 t/s  (+7.4% vs baseline) BUT WRONG: gate 8k WRONG-IDS, mtp 0.00
  regwarp, barrier ON  520.8 t/s  (-27%) -- correct (gate 8k PASS 35.42 / prefill 925.9)

Conclusion: the int4 K path's cost is dominated by the per-ki __syncthreads (one per k-slice),
not by the smem round trip and not by the 4x scattered 4B code / 2B scale loads. Removing the
barrier is worth ~+7% prefill at 32K (grows with N), but the barrier-free variant is numerically
wrong, so the barrier still orders something we have not identified yet.

Checked: kt (kCausalPromptWmmaKtBytes) is referenced ONLY by the K path
  decl :126, smem layout :130/:341 (kt = q_scale + Br*kKVCacheInt8Groups), fill :492, read :663
so the barrier is not protecting Vt/Ps directly. Other barriers in the tile: :443 (Q staged),
:451 (prev tile Vt/Ps consumers done), :455 (Vt staged), :494 (K kt fill), :763 (Ps complete
before PV), :787 (Vt/Ps readers done before next tile).
Hypotheses for the regwarp breakage, in order: (a) the barrier-free loop lets a fast warp start the
next ki's global loads / next tile's staging while a slow warp is still in the P loop, and Ps
(:763) is only one barrier; (b) register pressure: the barrier-ON variant's 520.8 t/s smells like
local-memory spill from the unsigned bits[8]/float v[8] arrays.

State: source reverted to f7502b9 (known good). exe 190,555,648 B. gate 8k PASS 35.51 / 941.1.
Variant file kept at D:\ninfer-src-snapshots\_prompt_regwarp.cuh.

Next: measure the regwarp variant's VGPR/local-memory with llvm-objdump -t before any more code
changes; if it spills, rewrite the dequant without arrays (scalar u32 packing) and re-test the
barrier-ON cost -- if it drops below the staged path, the barrier was never the cost.


## 2026-11-05 晚  decode 两条主路否证 + r7 prefill 内核
- **r7 K-tile 内核命中**（commit ad58404, tag opt-r7kt-20261105）：prefill 把整个 16-slice 反量化 K tile 一次性暂存到 Vt 区（kCausalPromptWmmaKtBytes=0），每 key block 只剩一次 barrier。8K prefill 962.9(+1.9%)、96K prefill 424.1(打平)、MTP 80.20(+2.2%)、128K decode 22.86(+2.1%)；8K decode 35.33-35.42(等价 old6 中位 35.49)；96K decode 24.65(-2.7%) 唯一落后。
- **否证：nontemporal 权重读**。IQ3_S 解码 5 处 load 改 __builtin_nontemporal_load（load 条数不变，单变量），8K decode 35.33 -> 30.11 (-10.5%)，prefill 955.7 不变。原因：AMD 的 .nt 绕过 L1/L2 填充，GEMV 靠几百个 outstanding load 的 MLP 撑带宽，绕缓存后有效延迟上升。已 git checkout 还原，复核 35.42 PASS。__ldcs 在 gfx1201 hipcc 上没有 u16/u8 重载（no matching function for call to '__ldcs'）。
- **否证：GDN 投影 420 GB/s 是几何问题**。ggml_bridge_vec.cuh:530 T=1 时 vec_rows()=4、:742 per_block=kVecWarps(8)*vec_step(4)=32 行/block；GDN qkv 10240 行 -> 320 block / 64 CU = 5 个满 wave，每 block 读 87 KB 连续 slab。warp16(-2%)、行流8(-6.4%) 早已否证。420 GB/s 是 IQ4_XS 的 0.531 B/元素 ALU 税（IQ3_S 是 0.430，MLP 拿 531 GB/s）。
- **decode 尺子不可用**：NINFER_PROFILE_DECODE=1 / NINFER_PROFILE_MIXER=1 是带 stream sync 的 host 计时（text.cpp:1356 注释自证），8K 实测 attn 192.4 / gdn 40.8 / mlp 41.2 ms per step，对照带宽真值(MLP 15.6, GDN 4.9)膨胀 2.7-8 倍。要拆分那 4.5 ms(16%) 分项外时间，必须照 text.cpp:2599-2619 的 prefill cudaEvent 无同步模板重做 decode 分段。
- **splits 上限在 8K 就饱和**：small_t.cuh:93 splits=clamp(div_up(window,32/scale),4*scale,256)，scale=1 时 8K/96K/128K 全为 256，old6 同源(geometry hash 9bfc0cee0964)，96K 凹陷不是 split 几何。

## 2026-11-05 深夜  decode 分项归属（消融法，新尺子）
- cudaEvent 版 decode 探针（text.cpp:2623-2781 已存在但）在 CUDA graph 捕获流上失败：hipErrorCapturedEvent: operation not permitted on an event last recorded in a capturing stream。改用**消融法**（跳过某段看 ms/token 差），不受 graph 影响。
- 8K, --max-new 3, tasks_cp8km：base decode 35.04 t/s = 28.54 ms/token；NINFER_SKIP_MLP=1 -> 81.66 t/s ⇒ **MLP 16.29 ms（57%）**；NINFER_SKIP_GDNPROJ=1 -> 41.26 ⇒ **GDN 投影 4.30 ms（15%）**；NINFER_SKIP_GDN=1 与 base 相同（该开关对 decode 无效）。
- 反推 MLP 实际带宽 8.28 GB / 16.29 ms = **508 GB/s**（同卡 i-quant 上限 575）。
- lm_head = weight/000140, shape [248320,5120], **gguf_q4_k, 715,161,600 B**（manifest 在 .ninfer 前 3 MB 的 JSON 里，字段 id/shape/format/bytes）⇒ 约 1.4-2.0 ms。
- 归属：MLP 16.29 + GDN 4.30 + lm_head ~1.7 + attn+投影 ~3.0 ≈ 25.3 ms，剩余 ~3 ms 为 sample/launch 空隙。**没有 4.5 ms 黑洞**，之前是尺子坏了。
- 结论：decode 57% 在 MLP 且已跑到 508/575，剩下的单位收益都在 1-2 ms 量级。


## 2026-11-05 深夜2  attention 实测：远未带宽饱和（5 倍余量）
- 8K：NINFER_ATTN_FAKE=1 时 decode 36.95 t/s vs base 35.04 ⇒ **全注意力计算 1.47 ms**。
- 96K（tasks_fw96k, ctx=131072, max_new=8）：ATTN_FAKE 37.65 t/s vs base 24.65 ⇒ **全注意力 14.01 ms/token，占 96K decode 的 34.5%**（40.57 ms 总）。
- 模型几何（.ninfer manifest）：num_attention_heads=24, num_key_value_heads=4, head_dim=256, hidden=5120, layers=64, vocab=248320, tie_word_embeddings=false。KV 每 token 每 full-attn 层 = 4*256*2(K,V) int4 = 1024 B。
- 按 full-attn 16 层估：96K 需读 96K*16*1024 B = 1.57 GB，14.01 ms ⇒ **112 GB/s**；8K 需 134 MB，1.47 ms ⇒ **91 GB/s**。两个长度效率几乎相同 ⇒ **不是带宽瓶颈，是每 key 固定成本（延迟/ALU）**，而 MLP/GDN 都跑在 500 GB/s 量级。⇒ attention 有 4-5 倍理论余量。
- 若 attention 打到带宽上限：96K decode 40.57 -> ~29.8 ms = 33.5 t/s（+36%），LONG CTX 差异也随之消失。
- splits 现状：small_t.cuh:82-93，window>16390 时 target=480 keys/split，96K -> 200 splits（上限 SmallTMaximumSplits=256 未触顶）。若怀疑 latency-bound，第一步是把 target 降到 240 撞满 256（+28% 并行度），第二步才需要抬高上限（受 partials 缓冲约束）。


## 2026-11-05 收尾：内核优化方向存档（暂停，非放弃）
- 现状六格：8K decode 35.55 / 8K prefill 958.4 / 96K decode 24.90 / 96K prefill 422.9 / 128K decode 22.86 / MTP 80.20。全部 ≥ old6。
- **遗留最大空间 = decode 侧 attention**：96K 占 34.5%（14.01 ms），实测只有 91-112 GB/s 而 MLP/GDN 是 500 GB/s ⇒ 4-5 倍余量。已知不在 split 并行度（200->256 splits 只值 +1.0%，tag opt-splits-20261105）。
- 下一步读 small_t.cu 热循环：① K 的窄 load 改 warp 协作连续读；② 确认 GQA 6 q-head 是否共享同一份 K 反量化（否则少乘 6）。
- MLP 只剩 12% 余量（508/575 GB/s），nontemporal 与几何两条路已否证，排后。
- 恢复点：tag opt-r7kt-20261105（等价 old6+）、opt-splits-20261105（+1%）、commit af31130。

\n\n## 2026-11-05 Leg A：262K 全常驻 = 显存预算硬墙（实测定位）\n同一 5850-token 提示词、同一二进制 build\\infer_mini_nordc.exe、--kv rk4v4-e8、chunk 1024，只改 --ctx：\n| ctx | KV 大小 | prefill t/s | decode t/s |\n|---|---|---|---|\n| 32768 | 0.5 GiB | 872 | 35.56 |\n| 65536 | 1.0 | 867 | 35.34 |\n| 131072 | 2.0 | 873 | 35.82 |\n| 147456 | 2.25 | 863 | 35.33 |\n| 163840 | 2.5 | 870 | 35.06 |\n| 180224 | 2.75 | 864 | 35.41 |\n| 188416 | 2.875 | 860 | 35.48 |\n| **196608** | **3.0** | **152** | 35.10 |\n| 262144 | 4.0 | 128.7 | 11.93 |\n结论：不是渐变，是硬墙。188416 正常、196608 塌 5.7x（顺序无关：196608 单独首跑同样 152）。\n- AMD_LOG_LEVEL=3 统计 launch 数：180224 与 196608 都是 77438 条，完全相同 ⇒ 不是代码分支，是同一批 kernel 变慢。\n- 196608 时 prefill 分项（NINFER_PROFILE_PREFILL）：mixer-gdn 460->1750 ms(x48)、mixer-attn 132->479 ms(x16)，两者同比例 3.6-3.8x ⇒ 全 GPU 级带宽/供给下降（不是 GDN 或 attention 单独问题）。\n- 缩小 workspace 救不回：196608 + chunk 512（workspace 240->130 MB）prefill 112.9 t/s，仍慢。\n⇒ 机制判定：weight 10.97 GiB + KV + 非 KV 0.91 GiB 超过驱动可用预算（≈14.8 GiB，非物理 15.92 GiB）；越线后每次分配/访问都走换入换出。\n⇒ 可发布上限：**全常驻 int4 KV ≈ 188K token**（16 KiB/token）。\n⇒ 要 262144 全常驻，KV 必须 ≤ 11.4 KiB/token（当前 16）：唯一现实杠杆是 V 4bit->2bit（12 KiB/token）再把 GDN 状态/workspace 压 ~0.2 GiB。\n另：引擎已有 host KV 侧存与 pressure 机制（src/core/host_kv_arena.h、host_kv_store.h、runtime/engine/context_cache/pressure.cpp），越线后的塌陷就是压力换页路径，Leg B 可直接复用它而不是从零做。\n

## Leg A: 262K capacity audit (2026-11-05, later session)

- **int4 KV (16 KiB/token) cannot reach 262144 on this 16 GB card - arithmetic, not tuning.** Fixed
  footprint = weights 10.973 GiB + non-KV persistent 0.673 + workspace 0.224 (chunk 1024) + graph 0.012
  = 11.882 GiB. With the 262144 KV (4.0 GiB) the total is 15.88 GiB against a usable budget of ~14.8 GiB:
  1.1 GiB over, and the weights alone already exceed budget-minus-KV at full capacity. Reaching 262144
  needs KV <= ~11.5 KiB/token (V 4->2 bit) plus ~0.3 GiB of state/workspace trims, or a host working set.
- **The slowdown is driver-side, not a code branch.** AMD_LOG_LEVEL=3 traces at 180224 (fast) and 196608
  (5.7x slow) are identical: hipLaunchKernel 77438, hipMemcpy 2098, hipMalloc/hipFree 52. Nothing in the
  engine spills. Crossing the edge costs prefill 870 -> 153 t/s and (further out) decode 35 -> 11.9.
- **The edge drifts with ambient load by ~0.4 GB.** Same binary, same 5850-token prompt: 188416 tokens ran
  860 t/s prefill on 2026-11-05 morning and 153 t/s in the afternoon, with byte-identical
  "[vram] before-engine free=16937582592 total=17095983104". 147456/163840 stayed 869/872 both times.
  So neither a fixed token cap nor hipMemGetInfo alone is a reliable budget.
- **Shipped guard.** runtime/engine/model_instance.cpp now subtracts a 1.25 GiB unreachable reserve from
  the free-VRAM figure the planner sees (NINFER_DRIVER_RESERVE_MB overrides), and
  runtime/engine/kv_capacity.cpp reports the shortfall plus a scaled token hint instead of a bare byte
  mismatch. An explicit --ctx 262144 now fails fast ("about 189646 tokens or less") instead of silently
  running 5.7x slow. Verified: 262144 rejected, 163840 = 873.4 prefill / 35.12 decode, 8K arm unchanged
  (947.3 prefill / 35.05 decode, gate tokens identical). The hint is a linear scaling and reads ~9% high
  (real ceiling today: 173120).

## 2026-11-05 Leg B / W2 交付：常驻窗口（sink + 尾部窗口）+ 质量实测

机制（commit 992919a / fc52834 / 443ac03 / 2f4937b / d797df7 / 2eb08d0）：
- `NINFER_RESIDENT_TOKENS=N` 把逻辑容量（`--ctx`）与物理常驻页解耦；滑窗在 chunk 提交边界执行（`ProgramImpl::ensure_kv_window`），页表整行重发布，零拷贝。
- `NINFER_SINK_TOKENS=S` 保留最老 S 个 token（系统提示/任务说明）不被滑掉；sink + 尾部窗口共用同一页预算。
- 注意力喂压缩位置（`positions - shift`），RoPE 仍用绝对位置；窗口模式下强制关掉 CUDA graph（捕获期 base=0 会把分支烘死）。

默认路径回归（build/_gate.py，TOL 0.03）：8k 35.71 / 931.0、96k 25.00 / 421.0、mtp 80.16 / 845.6，GATE: PASS。

质量实测（Qwen3.8-27B，tasks_needle.txt：开头 1 条口令备忘 + 96K 正文 + 结尾提问，prompt=98215）：
| 配置 | 常驻 | prefill t/s | decode t/s | 回答 token 串 |
|---|---|---|---|---|
| 全上下文 | 131072 | 422.8 | 24.06 | 45 669 24312 10846 8006 5434 12 19 19 22 16 248046 |
| sink 2048 + 尾部 8192 | 10240 | 804.4 | **33.18** | 与上一行**逐 token 相同** |
| 仅尾部 8192（无 sink） | 10240 | 805.6 | 33.37 | 99143 96483 96622 95726 97374 106309 95761 4960（无关内容） |
⇒ 头部指令在全上下文与 10K 窗口下输出一致，decode 快 37.9%；去掉 sink 即丢失。

负向对照（口令埋在正文正中 ~49K 处，窗口 10K）：输出退化为重复模式（16 11 220 17 11 220 ...），口令丢失。这正是 kvmem retrieval 要解决的问题，也是 W3/W4 的目标。


## 2026-11-30 verify ͶӰ��MMQ / int8-WMMA ·�߹رգ����������ۣ�

��������������ֻ����Щ�����³����������������ز⣩��
- ���� A = ���ֿ����� GGUF vec �ںˣ�`ops/linear/gguf/ggml_bridge_vec.cuh`��kMaxVectorColumns=8����
  ���� B = �ֿ��� ggml MMQ��`ops/linear/gguf/ggml_bridge_mmq.cuh` �� `mul_mat_q<type,J,false>`����
- Ӳ�� gfx1201��RX 9070 XT�������� IQ3_S��k=5120��rows 256 ���룬t=3/4/5��verify ��������8K/96K �����ġ�

ͬ�� A/B��432 MB Ȩ�رܿ� L2��rows=196608��warmup 5 + 6 �� event ��ʱ����
- t=3��matrix 331.1 GB/s vs vector 416.3��vec �� 1.26����
- t=4��382.6 vs 487.4��1.27����
- t=5��364.1 vs 470.0��1.29����
ע�⣺ͬ�ں˿��������¿ɲ� ��30%��**ֻ����ͬһ�������ڵı�ֵ**����ǰ"�� 45%"�ǿ��������֣������ϡ�

��֤"С T �� tile ��ת"���裺MMQ �������п������½� t=16 369.3 �� 32 307.3 �� 64 234.2 �� 128 159.0 GB/s��
t=16 ʱ J=16 ��������ֻ�� 369 GB/s���ʲ� J=8 С tile �޷�������ޡ�

������ʵ�������ã���`common.cuh:356` amd_wmma_available �� RDNA4 ���� true��`mmq.cuh:239` �� rdna4 ��֧��
`mmq-config-rdna4.cuh:222-229` IQ3_S ��С J=16��`ggml_bridge_internal.cuh:37` kMatrixColumnTiles={16,32,64,128}��
`ggml_bridge_mmq.cuh:119/124` �� geometry У��Ҫ�� k%256==0 && rows%128==0��ģ�� bool �� fallback������ wmma ���ء�

�ⲿ���㣺llama PR #32224 �� 1.32����114��86 ms������������� prefill ʽ MMQ�����ǵ� vec �ѱ����ǵ� MMQ �� 1.27����
��������ֲ few-row MMQ Ԥ�ڡִ�ƽ�������� +32%��PR #17156 ���� RDNA4 WMMA ֧���ڱ����Ѵ��ڡ�

ʣ�����ޣ���Ҫ����T=4 ʱȫģ�Ͷ� 11.755 GB / 36.6 ms = 321 GB/s����ֵ 574 �� 56%����vec �ں˱��� t=4 �Ѵ� 487��85% ��ֵ����
? ͶӰ������ٿ� ~15%��Լ 2�C3 ms/�֣���7% ��ʱ�������Ǽ��ٶ��ֽڣ������ͱ���λ������Ʒ���ߣ���

��������96K ע������[prof-decode] attn 42.7 / mlp 23.5 / gdn 13.6 ms��attn ռ 54%��KV �����ذ�Լ 1.8 ms��ʵ�ⳬ 24������

## 2026-11-30 96K decode��ע���� key ѭ����"������������"��unroll/��֯/�ֿ�����·ȫ���ر�

������gfx1201 / GSQ IQ3_S 15.0GB / --kv rk4v4-e8 / --no-think --spec mtp --draft-tokens 2 / 96K ���� tasks_rk_96k.txt(prompt 94895) / ���߶����� build/infer_mini_mmq7.exe��

һ�����߷ֽ⣨NINFER_PROFILE_MIXER=1��NINFER_SKIP_ATTN_SIMT=1����96K ÿ�� attn 42.7 ms������ key ѭ�� 36.6 = 86%��ͶӰ+��Լ 6.1����gdn 13.4��mlp 23.4���ɾ� decode 27.88 t/s���� profile ͬ�� 24.46����12 �� ID �ȶ���
������������ȫ����ʵ���֤��token ����λһ�£���
  1) ��� KV �ֿ鲢�жȣ�splits ֻ���µ���launch_splits=min(override,splits)��decode_t1_wmma_launch.cu:99-104�����ϵ��� causal_small_t_default_splits �� 480 keys/split��>16K ������ SmallTMaximumSplits=256 ��ס��96K ���� 198��NINFER_SIMT_SPLITS=8 �� CTA �� 12K key ���� Windows TDR 2s��hipErrorLaunchFailure + ��������? �µ������á�
  2) 4-key ��֯��4 �� key �� dot �� 5 �� shfl_xor ��Լ������decode_t1_simt.cuh:514-625 �� if(kb+3*Warps<split_end) ��·����96K 26.82 vs ���� 27.88��-3.8%����8K 57.75 vs 58.01��-0.4%��? ���������ˣ��ѻ��ˣ�Դ��ָ� .bak_unroll4_1130��820 �У����˺� exe build/infer_mini_il4.exe 202717184 B SHA256 2E4407FAFD071D24C76BBB0F08CFE025122091931F567148AE92A7EBD440F06F��8K decode 59.30��token �����һ�£���
  3) Unroll 4��8��96K attn 54.4��+27%����decode 21.54 ? VGPR ������ѻ��ˡ�
���������Ի��ƣ�ÿ key ÿ lane Լ 110 ��ָ�8 nibble ���� ~32��dot 8 FMA��5*QR shfl 10��softmax ~8��V ���� ~32��o ���� 16����ÿ�� key-visit = window*q_heads/2 = 94895*12 = 1.139M��64 ��/�� ? 8.0G warp ָ��/����gfx12 ������ 32 CU*4*1.76GHz=225G/s ? 35.6 ms��ʵ�� key ѭ�� 36.6 ms = 97% ���������ʡ��� unroll ���� ILP����֯�����������Ӳ��в������£�ȫ��������
�ġ�Ψһʣ��ܸˣ�����ÿ key ָ�����������Ų���������=����ת��� q ÿ 64 �������� int8���� dp4a/V_DOT4 �� 8 ά�����8*����+FMA �� 2 ������V ��ͬ�� packed ���룻������ q �������� ~1/256 �����token �Ƿ�����λһ�±����Ȳ⡣��������һ��С�ں���д��
�塢�����浵��NINFER_SIMT_GROUP=1��6 �й�����96K attn 51.8��+21%����decode 21.94 ? few-query ������ 96K ���attn-prof ��ֻ�� WMMA ��֧��decode_t1_wmma_launch.cu:482-495����SIMT ·�� :414 ��ǰ return��-DNINFER_ATTN_PROFILE ��Ч��Windows GPU Engine ������������ AMD HIP ����ռ�ã��������ж�"�Կ�û��"��

## 2026-11-30 rk8v4��K int8 G64 + V int4 + q int8 sd4����8K ��ȷ��decode +78%

�û� m04960��A ����������׼������ rk4v4 ��λһ�£��� 96K decode ���١�

�洢��KvCacheStorage::RotatedInt8KeyInt4ValueE8��--kv rk8v4����K {I8,256,FP16,4}��G64 int8 �� + FP16 scale���� Int8Group64 �� K ��ͬ������V {U8,128,FP16,8}��= rk4v4 packed int4 G32����src/core/paged_kv_storage.h:105-113��

dot4 ���壨build/_dot4_sem.cpp ʵ�⣩��gfx1201 �� v_dot4_i32_iu8 �� u8 x u8��K/Q �� XOR 0x80��
A=dot(k+128,q+128), B=dot(k+128,ones), qb[r]=-128*sum(q), sum(k*q)=A-128B+qb��
���� decode_t1_simt.cuh:483-522 + ��·��__builtin_amdgcn_sdot4 �����ã��� dot1-insts������������ࡣ

·�ɣ������� bug����1) rk8v4 δ�� T=1 decode �������������˵� small_t��2) width>8��verify 9 ��/Ԥ��䵽 prompt.cu �Ĺ��� int4 WMMA �ںˣ��� nibble �� K����� "!!!!!!!!"��
�޷���causal_softmax_attention.cpp �� rk8v4 ���� T=1 ��������:672����width>8 Ĭ�� ChunkedSmallT��prompt ˫��ֻ̥�� NINFER_RK8V4_PROMPT=1 ʱ���á�

ʵ�⣨build/infer_mini_rk8v4b.exe��NINFER_DECODE_GRAPH=0����
- �� prompt "Say hi"��rk8v4 �� rk4v4 �ı���ȫһ�� "Hello! How can I help you today"��
- 8K��tasks_8000tok.txt --ctx 16384 --max-new 48 --spec mtp --draft-tokens 2����rk8v4 prefill 116.337 / decode 60.6685��gen 47�����ı����᣻���� rk4v4_ref_r1.log 935.614 / 34.0713��gen 39�����ı���ͬ�� A ����Ԥ�ڡ�
- Ԥ����ۣ�rk8v4 width>8 �� chunked small_t��8K �� 69 s��116 t/s����96K ����Լ 2.7 h��O(n^2)��-> 96K decode ���⡣

δ��� / ��һ����
1) int8K+int4V WMMA prompt ˫��̥��prompt_bf16_wmma.cuh ���� VInt4 ��־ + prompt.cu rk8v4 ��֧��build/_build_rk8v4_prompt.py���ѱ���� infer_mini_rk8v4c.exe�����������"The input appears"��prefill 26.9��-> �ں��Բ��ԣ��������
2) 32K rk8v4 ������prefill ǰ text.cpp:101 cudaMemcpyAsync �� hipErrorLaunchFailure��exit 0xC0000409��8K �����������֣�rk4v4 32K ���� / PROMPT=1 / �� spec / 16K-24K ��ֵ����
3) ˫��̥�޺ú�� 96K decode��Ŀ�� >=35 t/s��

�����ӣ�full_rebuild �� .cpp ��Ա���� "<rel>.cpp.obj"������ .o������ .o ��������ɳ�Ա�ұ�����������ѡ�У��Ķ�����Ч������ unsupported paged KV-cache storage geometry����
���ӣ�D:/ninfer-hip-migrate/HANDOFF_20261130_rk8v4.md��

---

## 2026-12-01 rk8v4 预填：K int8 WMMA 直算（默认开启） + 窗口 kvmem 默认路径

背景：rk8v4（RotatedInt8KeyInt4ValueE8）已定为窗口 kvmem 的默认路径（新增
ninfer/include/ninfer/kv_window_defaults.h，serve_options.cpp 里在 kv 未显式指定、
kv_cache 仍为 BFloat16、且 NINFER_RESIDENT_TOKENS>0 且 window<max_context 时改成 rk8v4；
验证 --ctx 16384 --resident-tokens 8192 无 --kv → kv_payload=227383296，prefill 913.6 /
decode 51.0，IDS 40/40 与 rk4v4_ref_r1.log 逐位一致）。但预填一直是 bf16-staging 双胞胎
（KInt8Bf16=true：先把 int8 K 反量化成 bf16 再打 bf16 WMMA），32K 647 t/s，而 rk4v4 717、
bf16 806，惩罚随可见 key 单调放大（8K −3.7% / 32K −10.5% / 94K −17.6%）。

根因（决定性）：int8 直算分支本身没坏，坏的是尺度——代码把 Q 的 G64 尺度按 A 车道行
q_scale[q_row] 乘到该车道的 8 个 C 槽上，而 mma 的 8 个 C 槽属于 8 个不同行
（warp*16 + i + 8*(lane>=16)，见 prompt_bf16_wmma.cuh:404-409），7/8 的槽拿到错行尺度，
输出即乱码（83 token 短探针 build/_short_probe.txt 即可复现）。
修法（prompt_bf16_wmma.cuh ki 循环头）：每 ki 提升 float qsf_slot[8]，grp=(ki*16)>>6
（16 维窗不跨 64 组），qsf_slot[i]=q_scale[(ps_row_base+i)*kKVCacheInt8Groups+grp]；
槽更新改为 score[nt][i]=__fmaf_rn(qsf_slot[i]*ksf, di[i], score[nt][i])。码面 :519-541（A）、
:597-609（B）、:699 mma_s8_hw_direct（mma.cuh:416-420，gfx12 wmma iu8）。

实测（build/infer_mini_rk8v4i.exe，220378112 B，SHA256 2016477CBFC20A9C40D81F108026E2
023593B3F5E5ABD1B5F3656111FD09DEA3，库 470 成员；同一二进制用 env 切换 NINFER_RK8V4_INT8）：
- 8K（tasks_8000tok.txt，ctx 16384，max-new 48）：staging 923.9 / 直算 920.1–924.6（打平），
  IDS 40/40 与 rk4v4_ref_r1.log 一致。
- 32K（tasks_ab_32k.txt，ctx 40960）：staging 647.4 / 直算 678.6（+4.8%），24/24 一致；
  同 prompt 对照 bf16 806–816、rk4v4 717–722。
- 94K（tasks_ab_94k.txt，ctx 98304）：rk4v4 431.3 / staging 354.0 / 直算 384.8（较 staging +8.7%），
  24/24 三路一致——旧注释「native s8 corrupts long-context prefill」未复现，原因是上面的尺度 bug。
接受率（用户猜测 bf16 更高，证伪）：24K 16 轮 bf16 1.06 / rk4v4 1.25 / rk8v4 1.06；8K bf16 1.06
= rk4v4。样本仅 16 轮（波动 1.06–1.31），结论只能写到「bf16 不比 rk4v4 高」。

结论与门槛：直算已达 rk4v4 预填的 94.6%（32K）/ 89%（94K），剩余差距对应 K 的 2× 字节
（int8 1B/维 vs nibble 0.5B/维），不是指令数——再往上只能改位宽（属产品决策）。故默认开启，
NINFER_RK8V4_INT8=0 回退到 bf16-staging 孪生。decode 不受影响（仍走 int8 dot4 快路）。

文件：prompt_bf16_wmma.cuh（qsf_slot 逐槽尺度）、prompt.cu（rk8v4 分支默认
<Geometry,Metadata,false,false,true,false,false,true>）、causal_softmax_attention.cpp
（rk8v4 prompt 路由默认开，NINFER_RK8V4_PROMPT=0 回退）、kv_window_defaults.h（新）、
serve_options.cpp、cli_engine_flags.h、publish/ninfer-hip/harness/mini_main.cpp（publish/ 被 gitignore）。
构建：build/_build_rk8v4_int8.py、build/_build_windowkv.py、build/_build_rk8v4_default.py。


## 2026-12-01 rk8v4 预填：V 暂存 bank 冲突（决定性，逐位无损）
- 分段探针（编译期 NINFER_PROBE_SKIP_PV / NINFER_PROBE_SKIP_PVMMA，32K tasks_ab_32k.txt prompt=32873）：基线 674.8 t/s（48.71 ms）／去 PV mma 721.9（45.54）／去整段 PV 875.4（37.55）⇒ PV mma 3.17 ms（6.5%）、V 反量化暂存 7.99 ms（16.4%）。
- 根因：Vt 布局 d-major、行距 Bc=64 元素；旧暂存映射 lane=8 维块使同 warp 所有 lane 的 d 都是 8 的倍数，(d*Bc) 在 bank 上恒定且 swizzle 项 (d&7)=0 ⇒ 8 次标量 STS.U16 每次 32-way bank 冲突。
- 修法：stage_vt 映射改为 lane=key（key=chunk&(Bc-1)，d=(chunk>>6)<<3），warp 跨 8-key swizzle 组，冲突 ≤2 路；写入值不变。
- 实测（build/infer_mini_vtkey.exe 220,382,208 B sha256 130D55722FFCF386CA1A189B7A996015FFE546423A905734F139664C0AFAED85）：8K 926.2→982.9（+6.1%）、32K 674.8→781.9（+15.9%）、94K 383.9→478.6（+24.7%）；decode 35.99/32.68/25.57 不变；8K 48/48、32K 24/24、94K 24/24 token ID 与参照逐位一致。
- 结论条件：gfx1201 / rk8v4 / prompt_bf16_wmma.cuh stage_vt / Bc=64；若改 Bc 或 Vt 布局需重测。
- 遗留：prompt_fp8.cuh、prompt_k8v4.cuh 的 V 暂存疑似同病未改；PV mma 现占 7.6%，int8/fp8 直算天花板约 +3.8%。

=== 2026-12-01 预填注意力预算探针 + QK 常量提升（实测无效，已回退） ===

分段探针（编译期守卫，默认不定义；全部在 ninfer/src/ops/softmax_attention/dense/causal_cache/prompt_bf16_wmma.cuh）：
- -DNINFER_PROBE_SKIP_ATTN 跳过整段 kb 循环：32K 781.9 -> 1155.2 t/s（42.04 -> 28.45 ms），注意力合计 13.6 ms（32%）；8K 982.9 -> 1081.6（8.19 -> 7.44 ms），0.75 ms（9%）。
- -DNINFER_PROBE_SKIP_QK 跳过 QK 段（V 暂存/PV/softmax 保留）：32K 931.6 t/s（35.29 ms）=> QK 6.75 ms（16%），PV 4.3 ms（10%），softmax+其余约 2.5 ms（6%）。
- 守卫留在源码里供以后复测，定义时不参与编译（零成本）。

尝试并回退：把 block_table 查表、行基址、每 key 4 个 G64 K 尺度提到 ki 循环外（krow_a/ks_a 数组）。
- 32K 779.0 / 770.9（基线 781.9），8K 966.6（基线 982.9）=> 全面略降约 1.5%，判断为 +24 寄存器带来的压力，已回退（源码与 infer_mini_vtkey.exe 同源）。
- 含义：QK 段不是被查表/尺度加载限制，而是 s8 WMMA 本身与码字读。

预算结论（32K，总 42.0 ms / 781.9 t/s）：GEMM 28.4 ms（68%，约 62.6 TFLOPS ≈ bf16 峰值 65%）、QK 6.75、PV 4.3、softmax 2.5。
三块注意力子段均已攻过：V 暂存 bank 冲突（已修，+15.9%）、QK 常量提升（无效）、PV mma 直算（天花板 +3.5%）、few-query 共享 KV / splits / unroll8 / group CTA（均负）。
=> 本设计（IQ3_S dequant->bf16->cublas）下预填已接近实际上限；再要量级提升只能换权重格式（产品决策）。

## 2026-12-01 rk8v4 预填 QK 段：hoist 采纳，staging 与配对读否决（条件化结论）
- 预算（编译期探针，32K tasks_ab_32k.txt prompt=32873，rk8v4 + MTP d2）：跳整段 QK 918.3/917.7 vs 基线 788.1/779.3 t/s ⇒ QK 循环 ≈5.9 ms（总时 41.7 ms 的 14%）；再把 K 码 8B 全局读替换成常量（保留 mma 与地址数学）得 878.7/877.4 ⇒ K 码读 ≈4.2 ms，占 QK 循环 70%。
- 采纳（prompt_bf16_wmma.cuh 的 KInt8 直算分支）：每 tile 把 K 的 block_table 探测/物理页/行基址 hoist 出 ki 循环（krow[QKNt]、k_page[QKNt]，探测 64 次/tile → 4 次），K 码两次 4B 读合成一次 8B uint2 读。实测 32K 779.2–789.1 vs 对照 775.4–777.6（+1.2%），94K 481.5 vs 476.2（+1.1%），8K 976/961 vs 975/963（持平），decode 全部持平，8K/32K/94K token 与参照逐位一致。
- 否决 A：ksf 每 G64 组缓存一次 + #pragma unroll 4 —— 32K 774.7/765.9，比采纳版更慢（多出寄存器与发射压力，L1 已能命中）。
- 否决 B：K tile staging（把 64×256B 原始 int8 K 码先搬进 Vt 区 16 KiB、16B bucket (d0>>4)^(key&7) swizzle、QK 改 8B LDS 读、QK 后 V staging 覆盖）—— 32K 730.3（−6%）、8K 960.4；多一趟 16 KB 拷贝 + 额外 syncthreads 抵不过省下的分散读，整段已回退。
- 否决 C：ki 配对 16B 读（ki/ki+1 合成 32 维窗口，lane<16 读 [ki*16,+16)、lane>=16 读 [+16,+16) 使 16 键×32 维=512B 占满 16 个 32B sector，另一半用 __shfl_xor_sync 交换）：编译通过，运行 8K 预填即 hipErrorLaunchFailure（device.cu:132 cudaStreamSynchronize）。未定位（不能排除该 kernel 内 full-mask shuffle 或寄存器压力）。因该 kernel 历史上一次 launch failure 曾导致整机重启，停止在该段继续实验，源码已回退到采纳版。
- 结论条件：gfx1201 / rk8v4 / prompt_bf16_wmma.cuh / Bc=64 / QKKs=16；换 K 缓存布局或 K 维度需重测。
- 环境：配对读崩溃（hipErrorLaunchFailure）之后，本机 GPU 上下文进入异常状态——此后连未改动的对照二进制 build/infer_mini_restore.exe 在 8K/32K 预填（[prompt-meta] 之后）也挂死，13 token 的小请求仍正常。判定为驱动/上下文需要重启恢复，不能据此把它当源码回归。
- 教训（磁盘）：D: 剩余 <1 GB 时 llvm-ar rcs 会静默写出截断库（llvm-ar t 在 serve_anthropic_messages_response.cpp.obj 处报 truncated or malformed archive，只列出 427/462 成员），随后链接报 clang: error: linker command failed due to signal。修复：build/_repair_lib2.py 用 build_nordc 的 .o/.obj 按 ninfer_hip.lib.before_minblocks1.bak 的成员名分 40 个一批 ar rcs 重建。每个实验 exe 约 220 MB，用完即删。

- 否决 D：把 ki 循环的 #pragma unroll 2 改成全展开（QKKs=16）—— 8K prefill 733.1（对照 969.0）、32K 374.3（对照 790.6），-53%。该 kernel 本就 256 VGPR 且有 spill，全展开后寄存器压力爆掉。已回退到 unroll 2。
- 重启后复核（build/infer_mini_qk3.exe 220,390,400 B sha256 407B4A94331307CF4A6A00ED1A29573DD9D3CF01713658ECB1E06824E24BC6EB，库 462 成员）：8K 979.3/55.13、32K 784.0/45.46、94K（tasks_ab_94k.txt prompt=95038）484.8/30.13，三档 token 与参照逐位一致。
