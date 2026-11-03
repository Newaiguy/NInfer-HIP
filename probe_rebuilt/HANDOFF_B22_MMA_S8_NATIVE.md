# 🚀 交接文档 B22：mma_s8 原生 i8 WMMA 落地 + int8 QK 全链路原生化（2026-10-08）

> **本会话干了什么**：① 实现 `mma_s8`（替换 `__builtin_trap()`），NVIDIA `m16n8k32.s8` 语义 → gfx12 原生 i8 WMMA（2× k16 链式重打包），探针位精确认证；② **prefill + decode 双路 int8 QK 原生化**：Q/K raw int8 codes 直接喂 gfx12 i8 WMMA（`mma_s8_hw_direct`），省掉反量化。验证全绿。上一份：`HANDOFF_B21_P02_FIXED.md`（P0-2 已关闭）+ `HANDOFF_MASTER.md`（总纲）。

## 一、一句话现状
**int8 QK 全链路（prefill + decode）原生 i8 WMMA，不再反量化成 bf16**。cap 逐字全绿；**int8 @32768 decode 11.8 → 18.49 t/s（+57%）**、@8192 26.07 t/s；@100k 长上下文无坍缩。`mma_s8` trap 死路已关闭。

## 二、实现细节（必读）
1. **`ops/common/mma.cuh`**（`NINFER_HW_WMMMA` 块内）：
   - `mma_s8_hw_pack_a` / `mma_s8_hw_pack_b`：NVIDIA m16n8k32 布局 → gfx12 V2i（无 shfl 发散，先 shfl 双候选再寄存器选）
   - `mma_s8_hw`：NVIDIA 完整 m16n8k32.s8（2× `__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true,...)` 链式 + D 回读）
   - `mma_s8_hw_direct`：**gfx12 布局直通单步**（A/B 已是硬件布局），供 prefill/decode KInt8 QK
   - `mma_s8` dispatch：宏开 → `mma_s8_hw`；宏关 → trap
2. **gfx12 i8 WMMA 事实**：只有 k16（`16x16x16`），**无 `16x16x32_iu8`**（但有 `16x16x32_iu4` = int4 KV 的 k32 快速路，将来 rk4v4 可用）。"MMA 数减半"不成立，收益在**省反量化**。
3. **`prompt_bf16_wmma.cuh` KInt8 QK**（prefill）：
   - A：smem `q_i8[byte_off..+8)` raw 8 codes（swizzle 保证 gfx12 A 布局）→ V2i
   - B：cache K raw 8 codes（d 连续）→ V2i
   - D（s32）= 整数点积；`score[nt][i] = fmaf(qs*ks, D[i], score)`
   - scale：`qs = q_scale[q_row*4 + d0>>6]`（A 行 scale，与旧反量化等价）、`ks`（K G64 scale）
   - `#ifdef NINFER_HW_WMMMA` 包裹，宏关回退 bf16 反量化
4. **`decode_t1_wmma.cuh` KInt8 QK**（decode，本会话新增）：
   - Q staging 增加量化：旋转后 `kv_cache_int8_quant_params` + codes 存 `q_s`（reinterpret int8，**非 swizzle d 连续**）+ `q_scale_s`（16 行 × 4 组新 smem）
   - QK：Q codes（q_s）+ K codes（cache）→ `mma_s8_hw_direct` → `score[nt][i] = fmaf(qs*ks, D[i], score)`
   - scale：`qs = q_scale_s[row_idx*4 + d0>>6]`、`ks = cache_k_scale[...]`
   - KInt4E8 保持 bf16（无对称 i8 Q carrier）；宏关回退 bf16 反量化

## 三、验证矩阵（全部实测）
| 项 | 结果 |
|---|---|
| `probe_mma_s8`（随机 int8 vs CPU s32 oracle）| **位精确 ALL PASS** |
| int8 cap75/55 逐字（prefill+decode 双路原生）| ✓ cap75/55 均 finish=3 |
| bf16 cap75/55 逐字 | ✓ 未破坏 |
| **int8 @32768 decode** | **18.49 t/s**（旧 11.8，**+57%**）|
| int8 @8192 decode | 26.07 t/s |
| int8 @100000（ctx 100000, ids_95232, gen 40）| ✓ 40 token 无坍缩，11.14 t/s |
| bf16 @95232（ctx 97280, gen 20）| ✓ 正常，13.0 t/s |
| int8 cap75 prefill 时长 | 168 ms（旧 234 ms，-28%）|

## 四、环境/构建（必读）
- `probe_rebuilt/compile_one.py` 已补回 `-DNINFER_HW_WMMMA`（曾缺失 → 重编 WMMA 内核会退化成软件模拟 4-6x 慢）
- 新增探针：`probe_mma_s8.cu` + `build_probe_mma_s8.py`、`probe_i8_k32.cu` + `build_probe_i8_k32.py`
- **⚠️ CLI 坑（踩了两次）**：`--ctx N --ids ids_N.txt` 时 **ctx 必须 > ids 数**，否则 finish=2 ContextCapacity 提前退出（@95232、@32768 都中招）。跑长上下文用 `--ctx` 比 ids 大 ~8%（如 ids_32768 → ctx 34000）

## 七、⚠️ bf16 decode 掉速分析（用户质疑"越搞越慢"，本会话实测定位）
**现象**：HANDOFF_MASTER L66 记 bf16 @32k **28.9** / @100k **21.39**，但 L104 自述"实际 15.1 / 11.8，待 profile"。用户质疑项目越搞越慢。**本会话实测**：
| bf16 @32k（ids_32768, ctx 34000, 同参数）| decode |
|---|---|
| **chunked GDN**（`NINFER_GDN_CHUNKED=1` 回滚）| **22.05 t/s** |
| recurrent GDN（B19 默认）| **19.9 t/s** |
| int8 @32k（原生 i8 QK）| 18.49 t/s |

**账目闭合（per-op profile）**：
- GEMV（ternary）：**0.54 ms/层 × 64 = 34.6 ms/step 未退化**（= 28.9 t/s 的组成），v9 访问模式仍在文档水平
- attention：**0.91 ms/层 × 16 full-attn 层 ≈ 14.6 ms/step** @32k（decode_t1_wmma，`NINFER_ATTN_TIME` 实测）
- 合计 49.2 ms ≈ 实测 48.6 ms（20.5 t/s）✓
**结论**：
1. **"越搞越慢"的主因不是 GEMV（它没退化），是 attention 一直被低估**——文档 28.9 t/s 时代 attention 的 14.6ms 没算进去（HANDOFF_MASTER L147 也写过"attn @100k 74ms、效率 18%"）。attention 效率 18%（4 warp 只有 1 个干活）是既有的墙，之前被 GEMV 主导的表象掩盖。
2. **B19 recurrent GDN 让 decode 掉 ~10%**（22.05 → 19.9）：B19 只测了 prefill +16%，没测 decode T=1 反而慢。**建议默认回 chunked GDN**（或让 GDN 按 T 分派：T=1 用 chunked，大 T 用 recurrent）。
3. int8 路径本身从 11.8 → 18.49 在变快；「int8 应超 bf16」成立的物理前提是 KV 省带宽，但 attention 带宽没打满前收益被掩盖。

## 八、下一步（更新后的优先级）
1. **P0-1 decode attention 满带宽读 KV**（30 生死线主攻）：attn 14.6ms→目标 <5ms。做法：KV cache-line(128B) 满宽读、GQA 6 行特化（4 warp 只 1 干活 = 4× 浪费）、s_waitcnt 软件流水、int8 K 一次反量化进 smem 共享
2. **翻转 GDN 默认回 chunked**（decode +10%，prefill 影响待复测；或按 T 分派）
3. rk4v4-e8 用 `mma_s8_hw_direct` / iu4 k32 变体
4. P2-1 三元 GEMM wide-K 双 K 融合（prefill 主攻）

## 十、⚠️ int8 attention 7% 带宽效率根因（本会话定位，P0-1 主攻依据）
**实测**：@32k int8 attention **1.43ms/层 × 16 = 22.9ms/step**，bf16 0.91ms×16 = 14.6ms。理论下限：@32k 每层每 kv_head 读 K+V = 32768×256×1B×2 = 16MB，4 kv_head × 16 层 = 1GB/step ÷ 615GB/s = **1.63ms/step**。**int8 效率仅 7%**（bf16 22%），int8 反而更差——不是反量化残留（QK 已原生 i8），是**读取模式**：
- **K 布局 [page][head][token][d]，d 连续，token 间距 256B**（`paged_kv_element_offset` 实锤）
- QK B 构建：16 lane 读 16 个不同 key 的同一 d0 段 → **地址间隔 256B，16 个独立 8B 散读，sector 利用 1/4**
- 加上 int8 每 8B 还多一次 scale 读取，Vt staging 反量化残留 → 倒挂
**修复方向（P0-1 本体）**：
1. **K staging 进 smem**（满宽读 64 key × 256 dims codes 转置，QK 从 smem 组装 B，消除散读 + scale 读取）——smem 需 16KB，动态提升到 64K（gfx12 cap，prompt KInt8 已用过）
2. **Vt staging 满宽反量化**（一次 128B 读 128 codes 批量反量化，替代逐 8 维小口）
3. **GQA/warp 复用**：4 warp 只 1 干活（`if (warp==0)` L618），T=1 6 行 query 挤在 1 warp
4. 之后：**int4（iu4 k32）**——k32 单指令 2× 吞吐 + KV 再减半，NInfer 原项目 rk4v4-e8 已为此铺路

## 十一、量化路线结论（用户问 nvfp4/int4）
- NInfer 原项目是多量化家族（`ninfer/include/ninfer/types.h` L30-44）：BF16/Fp16/Int8Group64/Fp8E4M3/Nvfp4Group16/Fp8KeyNvfp4Value/Q4_0/RotatedInt4KeyInt4ValueE8
- **int4（iu4）是终极路线**：AMD 原生 `__builtin_amdgcn_wmma_i32_16x16x32_iu4_w32_gfx12` = **k32 单指令**（int8 k16 的 2 倍吞吐）+ KV 0.5B/维
- **nvfp4 是死路**：AMD 无 nvfp4 概念（`mma_nvfp4_e4m3` 是 trap）
- int4 门槛 = 精度（16 级，cap75 实测翻转）→ 用原项目 E8 格点（rk4v4-e8）救

## 九、已证实/死路
- ✅ gfx12 i8 WMMA k16 布局 = bf16 同款；`mma_s8` 重打包位精确
- ✅ int8 QK 原生化（prefill -28%、decode +57%）——**省反量化是收益，不是 MMA 数**
- ✅ **GEMV v9 未退化**（0.54ms/层实测）；❌ 文档 28.9 是"无 attention 账"的乐观数
- ❌ gfx12 无 `16x16x32_iu8`（**iu4 有 k32**）
- ❌ **recurrent GDN 在 decode T=1 掉速 10%**（B19 只测了 prefill）
- ❌ int8 attention 当前 **7% 带宽效率**（K 散读 + scale + Vt 反量化残留），P0-1 主攻

## 十二、K-staging 尝试（已回滚，未合入，教训存档）
- 目标：为 decode KInt8 增加 32-key smem staging，消除 QK 的 token-stride 256B 散读（P0-1）。
- 结果：半块 staging（8KiB）实验后 cap 出现不稳定输出；完整回滚后源码已清除所有 `k_s`/`KStage` 残留，launch 恢复 40KiB 动态 smem。**当前交付状态仍是 B22 原生 i8 QK，不含 K staging。**
- 后续用 dump 对比证明 int8（含 bf16 对照 cap 5/5 稳定）存在偶发波动（§十三），与 staging 合入解耦。
- 教训：生产 kernel 上边改边测，很难区分"改动 bug / 既有 int8 抖动"。下一次先独立探针验证布局 bit-exact，再合入。

## 十三、⚠️ 修正：GDN 不是 decode 掉速元凶（推翻十章的初步结论）
- 核实 `gated_delta_net.cpp` L259 命名反逻辑：代码实际是 **无 env = prefill 走 chunked，`NINFER_GDN_CHUNKED=1` = 强制 recurrent**。
- 实测 @32k decode：**recurrent = 22.05 t/s（更快），chunked（默认）= 19.9**——B19 的方向在 decode 也是对的，GDN 不是掉速点。**此前"回滚 GDN +10%"结论作废**。
- int8 attention 慢（1.43ms/层 vs bf16 0.91ms）真正主因 = **Vt staging 逐 8 维反量化路径**（int8 每 chunk 读 8 codes + 1 scale + 8 次 dequant + 8 写，指令数 ≫ bf16 直接 copy）。
- 确定性验证：bf16 cap 5/5 稳定，int8 cap 3/5（2/5 尾部 "!" = B21 已知 int8 量化边界抖动，非本轮引入）。

## 十七、key-major 二次合入失败的定位过程（存档）
- 在 padding 修复稳定基础上第一次重试 key-major：cap 出现 BAD V scale（有效 key 却 vsf=inf）→ 回滚
- 写 `probe_vt_keymajor_multi.cu` 复刻生产寻址（分页 scale 平面 + physical_pages_s + 多 block + padding 58/64 场景）→ **复现 14811 diffs**
- diff 详情一锤定音：key 0 dims 0..15 = `d2 d3 d4 d5 d6 0 0 0 ...`——**put8 写死 d+0..d+7，dims+8..15 漏写**
- 修复（put8 加 off 参数）→ 探针 bit-exact → §十八 的成功合入

## 十八、key-major 合入 + 诊断链（staging/PV 排除 → 并行度）
key-major Vt staging 修复合入（put8 覆盖 bug，探针验证）；实测 @8192 26.42（+0.2% 无收益）→ `NINFER_DECODE_NO_PV` 实测 PV 非瓶颈 → @8192 attn 0.53ms vs KV 下限 7µs → **非带宽是并行度**（4×64 CTA 仅 warp0 干活 ≈ 2% warp 槽）。`NINFER_WMMA_SPLITS` 旋钮合入（128 splits @32k +4.6%），饱和因 Q staging 每 CTA 冗余 → 引出 §十九 的 Q 去重 + per-warp 重构。

## 十九、🎯 B22 收官：Q staging 去重 + per-warp split 重构（attention -57%，2026-10-08）
**两项结构优化先后合入，全部实测验证**：
1. **Q staging 去重**：新增 `causal_decode_t1_q_stage_kernel`（每层每 kv_head 一次旋转+G64 量化 → global scratch [kv_heads][16][256]+scales），主 kernel 各 split CTA 直读（原：每 CTA 重复旋转量化，@100k 5440 次/步）。主 kernel 签名 +`q_codes_g/q_scale_g`，KInt8 本地 staging 删除。
2. **per-warp split 重构**（KInt8 专用 body，`if constexpr(KInt8){...return;}` old body 零改动）：4 warp 各管一个 split（grid.y=ceil(splits/4)，warp→split 映射），**Vt smem staging 整个删除**（PV 从 paged cache 内联反量化 V 进 WMMA B fragment——T=1 reads every V value exactly once, so the smem round-trip bought nothing）。Ps 用 per-warp 16 行切片，partial 按 warp-local split 写（reducer 不变），append 后单 barrier（warp 独立无其他同步）。
实测：@8192 attention 0.39→0.23ms；@32k 21.26 t/s（x4 splits 前）。

## 二十三、⚠️ 计时系统证伪（WDDM 探针，改变所有 profile 结论）
`bench_wddm_overhead.cu` 实测：
- 空 kernel 启动开销 **0.72 µs（GPU 管道）/ 1.42 µs（CPU 提交）**——WDDM 启动开销极小，kernel 融合（为省 launch）无依据
- **event-pair 计时（e0→kernel→e1→sync）对短 kernel 严重失真**：85µs 的 kernel 报 **0.07µs**，空 kernel 报 0.00
**后果**：引擎里所有 per-op 计时（`[tern-gpu]`/`[attn-kernel]`/`[mtp-layer]`）**全部不可信**——"down GEMV 172µs"、"attn 0.23ms/层" 这些数字作废。引擎 vs bench 的 4.4x 矛盾 = 计时假象，不是 kernel 慢。
**可信的只有**：端到端 wall-clock decode t/s（20+ token 平均）+ 独立 back-to-back bench（`bench_gemv_wall` 模式：单 sync + 事件括住整批）。
**方法论修正（强制）**：以后任何 kernel 级对比都用 back-to-back bench；引擎级只看 @32k/@8192 wall-clock t/s + cap 逐字。GEMV ksplit（ks=4）的引擎收益需用 wall-clock A/B 重测（此前"中性"结论基于坏计时，可能实际有收益）。

## 二十二、GEMV wall bench 出果 + 引擎矛盾（B22 续）
**`bench_gemv_wall.cu`（真形状 n=5120/k=17408，隔离三墙 + ksplit 扫描，冷热 L2 一致）**：
| 变体 | GB/s |
|---|---|
| full（LDS+解码，=生产）| **432** |
| nodecode（仅 LDS+DRAM）| 1870 |
| noldsm（DRAM+ALU，无 LDS）| 709 |
| ksplit ks=2 / 4 / 7 / 14 | 580 / **594** / 577 / 517 |
**结论**：
1. **墙 = LDS 读 + t2 解码串行化**（单独跑各 709/1870，合起来只有 432）——不是 DRAM、不是 occupancy
2. **ks=4 最优**（+37% vs ks=1）；dispatch 已改 `ks_raw = (20480+n-1)/n`（n=5120 → 4）
3. **引擎级中性之谜**：bench 同 kernel 39µs vs 引擎实测 172µs（4.4x！）——最大嫌疑 = **WDDM 启动开销/时钟状态**（Windows 内核提交延迟 20-50µs/launch，且引擎连续满载降频）。这影响一切小 kernel，解法方向 = 减少启动数（kernel 融合/批处理）——也是 llama.cpp 在 Windows 上的做法
4. cap int8/bf16 ✓；@32k 23.15（ks=4 vs ks=7 噪声内）

## 二十四、B22 双任务收官：满宽回滚 + GEMV ks=4 定格（601 GB/s = 无 LDS 天花板的 86%）
**任务 2（QK/V 满宽）**：per-warp K tile（XOR swizzle）+ V tile（stage 期反量化）完整实现并通过 cap，但 A/B 一致变慢（@32k 21.6 vs 23.5、@8192 26.5 vs 28.0）→ 已回滚 inline 版。**根因**：两个 half-warp 合拉 16B 连续（2x 浪费非 4x），staging 开销 > 收益。结论已写进代码注释防重蹈。
**任务 1（GEMV wall bench + pipe）**：
- 三墙隔离：full 432 / nodecode 1870 / noldsm 709 → 墙 = LDS+解码串行化
- ksplit 扫描：ks=4 最优 **601.8 GB/s = 无 LDS 天花板（703）的 86%**——ksplit 并行度已基本隐藏 LDS 延迟
- pipe 变体（软件流水，寄存器数组 swap）实测 222 GB/s——寄存器压力反噬，v16 思路在此形状上同样死路
- wall-clock A/B（ksplit on/off @32k）：23.4/23.5 vs 23.4/23.5 —— **中性**（downs 仅占每步 0.13%，bench +37% 被稀释）
**GEMV 侧最终状态**：ks=4 dispatch 默认 + split-K 合入，601 GB/s = 接近内存天花板，GEMV 优化**基本到位**（剩余 15% 需无寄存器压力的 LDS 重叠方案，收益上限 ~15%×GEMV占比 ≈ 全步 4%）。

## 二十一、GEMV split-K（B22 续）：正确合入但收益小——GEMV 瓶颈另有根因
**实现**：`ternary_rowsplit_gemv.cuh` 新增 `ternary_pq2_gemv_smem_v9_ksplit_kernel`（group 范围分片 + fp32 partial）+ `ternary_gemv_ksplit_reduce_kernel`（定序求和，无 atomic 确定性）；dispatch 对 n<32768 的形状自动 k_splits=ceil(32768/n)（n=5120 → 7），static lazy partial buffer，`NINFER_GEMV_KSPLIT=0` 关闭。
**过程**：首版 cap 乱码 → 单元探针 `probe_gemv_ksplit.cu`（v9 vs ksplit vs CPU + per-slice partial dump）5 分钟定位 = **g4 循环 code 偏移写成 grp*32+lane*4（gg 双计）**，修复后探针全绿（ksplit 与 v9 位一致、partial 与 CPU 逐 slice 相等）。
**实测**：down GEMV 0.181→0.172ms（**仅 -5%**），k=6144 持平；@32k 23.11（vs 23.54 噪声内）；cap int8 3/3 + bf16 ✓。
**结论（重要）**：split-K 修了 occupancy 但 GEMV 仍只有 138GB/s（22%）——**GEMV 不是带宽/occupancy 瓶颈**（act L2 复用、scale 散读 16x 放大、ALU 链、launch 开销都是候选）。下轮需独立 benchmark（bench_gemv_variants 扩展）扫 k_splits/rows-per-warp/wave64，别在引擎里盲试。

## 二十、🏁 B22 最终数字：@32k 18.49 → 23.54 t/s（+27%）
x4 splits 默认化（KInt8 per-warp 后并行刻度盘）：实测 276=23.24 / 552=23.27（276 饱和）→ `decode_t1_wmma_launch.cu` 对 Int8Group64 默认 `splits *= 4`（NINFER_WMMA_SPLITS 仍可覆盖）。cap 3/3 逐字（无 env）。
**会话最终矩阵（int8，全部无 env 实测）**：
| 指标 | 会话开始 | 最终 | Δ |
|---|---|---|---|
| **@32k decode** | **18.49 t/s** | **23.54 t/s** | **+27%** |
| @8192 decode | 26.4 t/s | **28.01 t/s** | +6% |
| @8192 attention/层 | 0.53 ms | 0.23 ms | -57%（超 bf16）|
| int8 cap75/55 | 偶发 "!" | 逐字稳定 | padding+per-warp 修复 |
| bf16 cap | ✓ | ✓ | 零回归（old body 未动）|
**本轮三项合入**：① padding 写 0（B21 偶发 ! 根因关闭）② Q staging 去重（前置 kernel 每层一次）③ per-warp split 重构（KInt8 专用 body：4 warp 各管一 split、Vt smem 删除、V 内联反量化、单 barrier）。
**下一步（30 线剩余账）**：@32k 23.5 → 30 需 GEMV 29.4→~20ms（llama.cpp 同卡 80-100% 效率证明可行）+ attention 再砍（QK K 散读 4x sector 浪费、split 数继续放大 @100k）。int4（iu4 k32）是 KV 侧终极杠杆。
**两项结构优化先后合入，全部实测验证**：
1. **Q staging 去重**：新增 `causal_decode_t1_q_stage_kernel`（每层每 kv_head 一次旋转+G64 量化 → global scratch [kv_heads][16][256]+scales），主 kernel 各 split CTA 直读（原：每 CTA 重复旋转量化，@100k 5440 次/步）。主 kernel 签名 +`q_codes_g/q_scale_g`，KInt8 本地 staging 删除。
2. **per-warp split 重构**（KInt8 专用 body，`if constexpr(KInt8){...return;}` old body 零改动）：4 warp 各管一个 split（grid.y=ceil(splits/4)，warp→split 映射），**Vt smem staging 整个删除**（PV 从 paged cache 内联反量化 V 进 WMMA B fragment——T=1 每 V 值只读一次，smem 中转无收益），Ps 用 per-warp 16 行切片，partial 按 warp-local split 写（reducer 不变），append 后单 barrier（warp 独立无其他同步）。
**实测（全部本会话）**：
| 指标 | 会话开始 | 现在 | Δ |
|---|---|---|---|
| @8192 attention/层 | 0.53 ms | **0.23 ms** | **-57%（已超 bf16 的 0.41-0.48）** |
| @8192 decode | 26.4 t/s | 26.4*（attn 占比小）| 持平 |
| **@32k decode** | **18.49 t/s** | **21.26 t/s** | **+15%** |
| int8 cap75/55 | 偶发 "!" | **3/3+ 逐字**（padding 修复）| 稳定 |
| bf16 cap | ✓ | ✓（old body 零改动）| 不回归 |
*注：@8192 decode 提速被 GEMV 固定大头稀释；@32k+ attention 占比大处兑现。NINFER_WMMA_SPLITS 旋钮仍有效（per-warp 后等效 splits = grid.y×4）。
**构建注意**：主 kernel 签名 +`splits_alloc`（越界 slot 保护）；`compile_one.py` 带 `-DNINFER_HW_WMMMA`（新 body 有 #ifdef 保护，无宏回落 old body）。
**下一步**：① GEMV 攻坚（29.4→20ms，30 线的另一半天）② @100k 验证（attention 占比最大处，预期收益最大）③ QK K 满宽读（散读 4x sector 浪费仍在）④ int4（iu4 k32）。
**1. key-major Vt staging 最终合入成功**：
- 探针定位二次失败根因 = **`put8` 写死 d+0..d+7，第二次调用（dims+8..15）覆盖第一次**（低级 bug，探针 `probe_vt_keymajor_multi.cu` 复现生产多 block+padding 场景后 5 分钟定位）
- 修复后多 block+padding 探针 bit-exact（0 diffs）→ 以独立循环结构合入（`if constexpr(KInt8){key-major}else{d-major}`），cap 验证通过
- **实测：@8192 26.42 t/s（基线 26.37，+0.2%）——key-major 无实际收益**
**2. 决定性诊断链（推翻"staging 是瓶颈"假设）**：
- `NINFER_DECODE_NO_PV` 编译开关实测：去掉 PV decode 不变（25.5 vs 26.4，噪声内）→ **PV 不是瓶颈**
- key-major 3.8x staging 提速 → 整层 +0.2% → **Vt staging 不是瓶颈**
- @8192 单层 attention：int8 0.53ms vs bf16 0.41-0.48ms；**KV 读取物理下限 ~7µs/层 → attention 慢 80 倍，不是带宽是并行度**
- 并行度账：@8192 splits=64 → grid=4×64=256 CTA，每 CTA 只 warp 0 干 QK/PV → **有效并行 ~2% GPU warp 槽**
**3. NINFER_WMMA_SPLITS 并行度旋钮（已合入，default off）**：
- decode 两个入口（cached/append）的 splits 加 env override；kernel 对超 active 范围的 split 天然 no-op，reducer 按传入数消费
- 实测：@8192 128 splits → attention 0.53→0.44ms（-15%）；**@32k decode 18.49→19.35 t/s（+4.6%）**；@8192 decode +2.5%；cap 128 splits 逐字正确
- **饱和原因**：Q staging（旋转+G64 量化）每 CTA 重复，split 翻倍 → Q staging 冗余翻倍，抵消部分并行收益
**4. 下一步（优先级）**：
- @100k 实测 128 splits（attention 占比更大，预期收益更高）→ 决定是否转正默认
- Q staging 去重（全局一次而非每 CTA）解除 splits 饱和
- GQA warp 复用 / QK K 满宽读（K 散读 4x sector 浪费仍在）
- int4（iu4 k32）路线
- 在 padding 修复（十六节）稳定基础上重试 key-major Vt staging；cap 出现 BAD V scale（**有效 key** pos=57 key=52 却 vsf=inf），cap75/55 不稳。
- 对比：d-major 对同 key 不报（同 scale 读法不同：d-major `d>>6` 单组，key-major `grp0/d32+16>>6` 双组）→ **key-major 的 G64 组索引在某个 d32 边界仍算错**（疑似 d32=32..47 的 grp1 或 padding guard 与外层循环的交互）。
- **已完整回滚**，生产 = d-major + padding 写 0（cap 3/3 稳定，@8192 26.37 t/s）。
- 待查项（下一会话）：用探针专门验证 key-major 的 `grp1 = (d32+16)>>6` 在 d32 ∈ {0,32,64,...,224} 全部边界的正确性，尤其 **d32=224 时 (224+16)>>6 = 3** 是否越界（G64 组只有 0..3），以及 padding key 的 grp 读取是否应跳过。

## 十六、🔧 修复：int8 Vt staging padding 脏数据（B21"偶发 !"真根因，2026-10-08 实锤）
**根因**：`decode_t1_wmma.cuh` 的 int8 Vt staging 对 `key >= split_end || key > q_abs` 的 padding key **不写 Vt**（只 `if` 内读，无 `else` 写 0）→ smem 残留脏数据/读到未写 KV 的 inf scale → 偶发污染 PV → cap 尾部 "!"。
**修复**：照 `small_t_i8.cuh` 参考实现（L380 `store_vec 0`），padding key 显式写 0 到 Vt。
**验证**：int8 cap **5/5 逐字正确**（此前 3/5 抖动）；int8 @8192 decode **26.37 t/s**（基线 25.6，不回归）。
**意义**：① 消除了 B21 悬置的"int8 短上下文偶发 token"；② **解释了 key-major 合入失败的真正原因**（不是 key-major 索引错，是 Vt 脏数据在 key-major 下暴露）。现在 padding 修复后，key-major Vt staging 有干净基础可重试。

## 十五、key-major Vt staging 探针（成果保留）+ 生产合入失败（已回滚）
**探针 `probe_vt_keymajor.cu`（单 block 64 key × 256 dim）**：
- **bit-exact YES（0 diffs）**，**0.26x cycles（快 3.8 倍）**——key-major 映射（每线程 32 连续维 + scale 复用）在探针层验证有效
- 关键 bug 修复教训：32 维块跨 G64 组时第二个 16 维的组 = `(d32+16)>>6` 非 `(d32>>6)+1`
**生产合入却 regress**（BAD V scale pos=86 key=81 vsf=inf + cap55 空输出）：
- 探针只测单 block；生产 decode **多 block/split** 时 key 索引/scale 读取出错（key=81 在 cap55 window 87 内应有效却读到 inf scale）
- **已完整回滚**，当前源码 = B22 基线（cap 恢复）
**教训（第二次）**：decode kernel 的多 block split 语义（`k0 + key_l` 的 key 绝对索引、block_table 解析、split_end 边界）必须在**真实多 block 场景**验证，单 block 探针通过不等于生产安全。下一步若要再做，必须**先完整读透 key_blocks 循环 + split 边界逻辑**，或用最小 harvest 探针（多 block + block_table）验证。

## 十四、下轮主攻 + Vt 反量化探针结论（2026-10-08 实测）
**探针 `probe_vt_dequant.cu`（cycles/256-code 行，引擎真实 codec）**：
| 路径 | cycles | 相对 |
|---|---|---|
| 逐 8 维反量化（现状 `kv_cache_int8_dequant_i8x8_from`）| 21052 | 1.00x |
| 4-chunk 宽 ILP 反量化 | 20150 | 0.96x |
| **纯复制（bf16 路径）** | **1466** | **0.07x** |
**结论**：
1. **int8 attention 慢于 bf16 的主因 = Vt staging 反量化，比纯拷贝贵 ~14 倍**（实测实锤，非猜测）
2. **宽 ILP / 向量化反量化无效**（0.96x）——瓶颈是每 2 值一次 int→float + scale mul + `__float22bfloat162_rn` pack，算术本身
3. **可落地的优化 = V scale 后乘**：Vt 存 raw int8→bf16 值（不乘 vscale），PV 累加后/输出时一次乘 vscale（p×v_code×vscale = vscale×(p×v_code)）。省掉 staging 每值 scale mul（~1/4-1/3 反量化指令）。Vt 仍须 int→float+pack（大头），预计整体快 20-30%。
4. 仍待拆分 QK/PV 占比（NINFER_DECODE_PV_MARK + clock64），避免只省 staging 却动大手术。

- ✅ gfx12 i8 WMMA k16 布局 = bf16 同款；`mma_s8` 重打包位精确
- ✅ int8 QK 原生化（prefill -28%、decode +57%）——**省反量化是收益，不是 MMA 数**
- ✅ **GEMV v9 未退化**（0.54ms/层实测）；❌ 文档 28.9 是"无 attention 账"的乐观数
- ❌ gfx12 无 `16x16x32_iu8`（**iu4 有 k32**）
- ❌ **recurrent GDN 在 decode T=1 掉速 10%**（B19 只测了 prefill）
- ❌ int8 attention 当前 **7% 带宽效率**（K 散读 + scale + Vt 反量化残留），P0-1 主攻

> 模型 E:\ninfer-models\...；ids 在 D:\ninfer-hip-migrate\（ctx 必须 > ids 数）；探针/脚本在 probe_rebuilt\；验证输出 *_decode.out / *_native.out 同目录
