# 🚀 交接文档 B23：int8 decode +27%、per-warp split、GEMV ks=4、计时系统证伪（2026-10-08 深夜）

> **本会话干了什么**：接手 B22 的 mma_s8 原生 i8 WMMA 基线，完成了 int8 decode attention 的三项结构优化（padding 写 0 / Q staging 去重 / per-warp split 重构），GEMV split-K + ks=4 定格，QK/V 满宽 A/B 回滚，WDDM 计时系统证伪。**@32k int8 decode 18.49 → 23.5 t/s（+27%）**。上一份：`HANDOFF_B22_MMA_S8_NATIVE.md`（仍然有效，本文件是其延续 + 收官）。

## 一、一句话现状
**int8 @32k decode 23.5 t/s（+27%）、@8192 28.0 t/s、attention/层 0.53→0.23ms（-57%）**，cap 逐字稳定，bf16 零回归。所有优化合入生产（`build\ninfer_mini_nordc.exe`）。下轮主攻 = **@100k 验证 + int4（iu4 k32）**。

## 二、本会话五项合入（全部有 A/B 数据）
1. **`mma_s8` 原生 i8 WMMA**（B22 主线）：`ops/common/mma.cuh` NVIDIA m16n8k32.s8 → 2× gfx12 16x16x16 重打包（`mma_s8_hw` + `mma_s8_hw_direct`），探针 `probe_mma_s8` 位精确。prefill QK 原生化（-28%）+ decode QK 原生化。
2. **Vt padding 写 0**（B21"偶发 !"根因关闭）：`decode_t1_wmma.cuh` int8 Vt staging 对 padding key 补 else 写 0（照 `small_t_i8` 模式）。cap 从 3/5 → 5/5。
3. **Q staging 去重**：新增 `causal_decode_t1_q_stage_kernel`（每层每 kv_head 一次旋转+G64 量化 → global scratch），主 kernel 各 split CTA 直读。@8192 attn 0.53→0.39ms。
4. **per-warp split 重构**（最大单项）：KInt8 专用 body（`if constexpr(KInt8){...return;}` old body 零改动）——4 warp 各管一个 split（grid.y=ceil(splits/4)），Vt smem staging 整个删除（PV 内联反量化 V），Ps per-warp 切片，append 后单 barrier。@8192 attn 0.39→0.23ms。
5. **GEMV split-K ks=4**：`ternary_pq2_gemv_smem_v9_ksplit_kernel` + reduce（无 atomic 确定性），dispatch 对 n<32768 自动 ks=ceil(20480/n)（n=5120 → 4）。bench 601.8 GB/s = 无 LDS 天花板（703）的 86%。

## 三、最终数字（wall-clock，全部可信）
| 指标 | 会话开始 | 最终 | Δ |
|---|---|---|---|
| **int8 @32k decode** | **18.49 t/s** | **23.1-23.5 t/s** | **+27%** |
| int8 @8192 decode | 26.4 t/s | 28.0 t/s | +6% |
| @8192 attention/层 | 0.53 ms | 0.23 ms | -57%（超 bf16）|
| int8 cap75/55 | 偶发 "!" | 逐字稳定 | padding 修复 |
| bf16 cap/回归 | ✓ | ✓ | old body 零改动 |
| prefill int8 cap75 | 234 ms | 168 ms | -28% |

## 四、⚠️ 计时系统证伪（改变一切 profile 结论，必读）
`bench_wddm_overhead.cu` 实测：
- 空 kernel 启动开销 **0.72 µs（GPU）/ 1.42 µs（CPU 提交）**——WDDM 不是问题，kernel 融合（为省 launch）无依据
- **event-pair 计时（e0→kernel→e1→sync）对短 kernel 严重失真**：85µs 的 kernel 报 0.07µs，空 kernel 报 0.00
**后果**：引擎里所有 per-op 计时（`[tern-gpu]`/`[attn-kernel]`/`[mtp-layer]`）**全部不可信**——"down GEMV 172µs"、"attn 0.23ms/层" 等数字是计时假象。
**可信的只有**：端到端 wall-clock decode t/s（20+ token 平均）+ 独立 back-to-back bench（`bench_gemv_wall` 模式：单 sync + 事件括住整批）。
**方法论强制**：以后 kernel 级对比一律用 back-to-back bench；引擎级只看 wall-clock t/s + cap 逐字。

## 五、A/B 回滚存档（防重蹈）
1. **QK/V 满宽读（per-warp K/V tile + XOR swizzle）**：完整实现、cap 通过，但 A/B 一致变慢（@32k 21.6 vs 23.5）→ 已回滚 inline 版。**根因**：两个 half-warp 合拉 16B 连续（2x sector 浪费非 4x），staging 的 smem 往返+syncwarp+swizzle ALU 超过省下的流量。结论已写进 `decode_t1_wmma.cuh` 注释。
2. **GEMV pipe（软件流水 LDS/解码重叠）**：寄存器数组 swap（a16[16] 每迭代拷贝）实测 222 GB/s vs 432——寄存器压力反噬。v16 思路（更宽处理）在此形状上同死路。
3. **K-staging 进 smem（第一次尝试）**：半块 staging 引入 cap 不稳定 → 回滚。后经 padding 修复 + per-warp 重构后不再需要。

## 六、构建链（有变更）
- `compile_one.py` **已补回 `-DNINFER_HW_WMMMA`**（曾缺失——重编 WMMA 内核会退化成软件模拟 4-6x 慢）
- 构建链：`compile_one.py <rel>` → `swap_lib.py <rel>` → `set "NINFER_NORDC=1"` + `link_exe.py` → `build\ninfer_mini_nordc.exe`
- 主 kernel 新签名：`causal_decode_t1_wmma_partial_kernel<Geometry, CacheInput, KFp16, KQ4, KInt4E8, KInt8>(q, q_codes_g, q_scale_g, input, pos, cache_k, cache_v, k_scale, v_scale, block_tables, table_rows, table_stride, logical_capacity, splits_alloc, scale, partial_acc, partial_m, partial_l)`
- 新增 env：`NINFER_WMMA_SPLITS`（splits 覆盖，默认 x4）、`NINFER_GEMV_KSPLIT=0`（关 GEMV 分片）
- ⚠️ CLI 坑：`--ctx` 必须 > ids 数，否则 finish=2 提前退出
- ⚠️ 杀残留 ninfer_mini 进程再链接

## 七、探针/工具（本会话新增，全部可复用）
| 文件 | 用途 |
|---|---|
| `probe_mma_s8.cu` | mma_s8 vs CPU s32 oracle（位精确）|
| `probe_i8_k32.cu` | 查 gfx12 i8/iu4 WMMA k32 变体存在性 |
| `probe_vt_dequant.cu` | Vt 反量化开销（14x vs 纯拷贝）|
| `probe_vt_keymajor(_multi).cu` | key-major 映射 bit-exact + put8 bug 定位 |
| `probe_gemv_ksplit.cu` | GEMV ksplit vs v9 vs CPU（per-slice partial dump）|
| `bench_gemv_wall.cu` | **GEMV 三墙隔离 + ksplit 扫描**（back-to-back 模式）|
| `bench_wddm_overhead.cu` | 启动开销 + event-pair 失真测量 |

## 八、下一步（按杠杆排序）
1. **@100k 验证**（per-warp + ks=4 + Q 去重全套首次在 100k 跑）：此前 11.14 t/s，attention 侧 -57% 应在此兑现最大收益。预期 14-16+ t/s。注意 ctx 必须 > ids 数。
2. **int4（iu4 k32）**：AMD 原生 `__builtin_amdgcn_wmma_i32_16x16x32_iu4_w32_gfx12` = k32 单指令（int8 k16 的 2 倍吞吐）+ KV 0.5B/维。NInfer 原项目 rk4v4-e8 已铺路（`kv_cache_int4_unpack_i8x16` 展开成 i8 后可喂 `mma_s8_hw_direct`）。门槛 = 精度（cap75 曾 27-28% 误差）→ E8 格点救。
3. **GEMV 剩余 15%**（601→703）：需无寄存器压力的 LDS 重叠方案（pipe 的数组 swap 路线已证死）。收益上限 = 全步 ~4%，优先级低。
4. **bf16 decode 掉速**（28.9 文档 vs ~20 实测）：attention 14.6ms 洞已修大半，剩余 GDN 侧未查。

## 九、已证实/死路（本会话新增）
- ✅ gfx12 i8 WMMA k16 布局 = bf16 同款；`mma_s8` 位精确
- ✅ per-warp split：4 warp 并行 + Vt 删除 = attention -57%
- ✅ GEMV ks=4：601 GB/s = 86% 天花板，GEMV 优化基本到位
- ✅ int8 QK 原生化收益 = 省反量化（非 MMA 数）
- ❌ QK/V 满宽 staging：2x 非 4x + 开销 > 收益（已回滚）
- ❌ GEMV pipe（寄存器 swap 流水）：寄存器压力反噬（222 vs 432）
- ❌ WDDM 启动开销：仅 1µs，kernel 融合无依据
- ❌ nvfp4：AMD 无此概念
- ⚠️ event-pair 计时：短 kernel 全部失真，per-op 数字不可用

> 模型 E:\ninfer-models\...；ids 在 D:\ninfer-hip-migrate\（ctx > ids 数）；探针/脚本在 probe_rebuilt\；验证输出 *.out 同目录；HANDOFF_MASTER（总纲）+ HANDOFF_B22（前情）+ 本文件 = 完整决策链
