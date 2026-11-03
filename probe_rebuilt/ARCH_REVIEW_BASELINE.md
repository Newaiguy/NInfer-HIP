# NInfer→HIP 架构重审 — 实测基线（2026-10-07，全部本机实测）

> 用途：架构重审的"现实锚点"。所有数字本机实测，避免设计脱离实际。

## 一、硬件与模型
- RX 9070 XT (gfx1201 / Navi 48)，DRAM 流式探针 614.8 GB/s（95.5% 峰值）
- Ternary-Bonsai-2-27B-NInfer-v3：t2 三元权重 7.2GB，64 层（16 full-attn + 48 GDN），24q/4kv，head_dim 256，vocab 248320
- 构建：VS BuildTools 2022 + ROCm 7.2 hipcc --offload-arch=gfx1201

## 二、decode 现状（bf16，NINFER_DECODE_WMMA 默认 ON 后）
| ctx | 实测 t/s | 备注 |
|---|---|---|
| @2k | 20.17 | attn 8.5ms + gdn 10.7ms/step |
| @8k | 16.73 | |
| @32k | 15.12 | attn 138ms/step → decode_t1_wmma 后？待重测 |
| @100k | 11.76 | decode_t1_wmma + 正常文本 |
| 文档基线 | @32k 28.9 / @100k 21.39 | v9 GEMV + 未知 attn 配置 |

**int8（KInt8 decode_t1_wmma 已接入）**：
- cap75/55 逐字正确（decode 33.7/36.8 t/s @小规模）
- @32k 11.84 / @65k 10.0 / @80k 8.7 / @92k 7.5 t/s 全正常文本
- **@97k+ NaN（阈值 92k~97k）** ← 当前唯一正确性阻塞

## 三、prefill 现状（每 1024-token chunk 的 GPU 时间，NINFER_PROFILE_PREFILL）
| 段 | bf16 | int8 | 说明 |
|---|---|---|---|
| mixer-attn (16层) | 197→1163ms (随 keys 增) | 529→1629ms | O(T²) + int8 K 反量化冗余 4× |
| mixer-gdn (48层) | 1104ms | 1104ms | **chunked 路径慢**；recurrent 596ms (-46%) |
| mlp (64层) | 1072ms | 1072ms | **GEMM 已跑满 35.4 TFLOPS（WMMA2 峰值）** |
| 合计/chunk | ~2.4s | ~2.6s | @100k≈98×2.5≈250s |

**prefill 全量实测**：bf16 @100k 393s（recurrent GDN 后 328s）；int8 @100k 846s（KInt8 prompt 后；旧 chunked 85min）

## 四、已确认的结构性事实（设计约束）
1. ~~**gfx1201 无 int8/fp8 WMMA**（mma_s8 = trap）→ 量化 QK 必须 bf16 加宽~~ ❌ **已证伪（B20，2026-10-07 探针实测）**：gfx1201 **原生支持** i8/fp8/bf8/i4 WMMA（`__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12` / `fp8_fp8` / `bf8_bf8` / `iu4`），编译+运行+数值全 PASS。`mma_s8` 的 trap 是移植层无 CUDA 语义映射，**不是硬件不支持**。实现参数：① neg 标志=输入符号开关（neg=1 按有符号 int8 解释，0xFE→-2；neg=0 无符号，0xFE→254；**必须编译期常量**）；② i8 lane 布局与 bf16 实测布局一致（A: lane L<16→row L/k0..7，L≥16→row L-16/k8..15；B: lane L→k row L&15/col 半；D: 元素 i of lane L = D[i+8*(L≥16)][L%16]），pattern 对 CPU 参照全对；③ iu4 的 A/B 是单 i32（8 nibble/线程）。探针：`probe_rebuilt\bench_wmma_i8_fp8_gfx12.cu`（10 项全 PASS）。
2. ~~**三元 GEMM 已跑满 WMMA2**（34-35 TFLOPS = 峰值）→ mlp 无优化余量~~ ❌ **已证伪（B20）**：纯 bf16 WMMA GEMM 校准探针 `probe_rebuilt\bench_bf16_gemm_calib.cu`：Mode A（寄存器常驻纯 WMMA、满占用 2048 CTA）**163.6 TFLOPS**（≈官方 195 峰值按实际时钟折算）；Mode B（流式 bf16 GEMM，M=34816 N=512 K=5120，**零反量化**）仅 **39.2 TFLOPS** ≈ 引擎三元 35。**结论：矩阵单元健康（3.6× 余量），墙在"权重→WMMA 碎片的加载管线"（逐 lane 跨行 16B 非合并读 + 打包指令）**。三元解码本身不是瓶颈。prefill 正解 = GPUOpen wide-K 模板（宽位合并读 + LDS 暂存 + 双 K 融合），目标 60-100+ TFLOPS。
3. **recurrent GDN 比 chunked 快 46%**（launch 风暴 vs 单内核）→ GDN 应走 recurrent
4. **decode 默认路径（prefill WMMA 内核）@100k NaN + 慢** → 必须走 decode_t1_wmma
5. **decode_t1_wmma 长上下文数值稳定**（bf16 @100k 正常；int8 阈值 92k~97k 待查）
6. 带宽账：@100k decode 每步需读 7.2G 权重 + 6.55G KV(bf16) = 13.75G ÷ 615 = 22.4ms → 44.6 t/s 物理上限；30 t/s 需 ≥67% 效率

## 五、未解问题清单（按优先级）
1. **int8 decode @97k+ NaN**（阈值定位中；@92k 正常 @97k NaN，bf16 无此问题）
2. decode 性能 vs 文档基线差 ~2×（11.8 vs 21.4 @100k；attn 每步待重测）
3. attention O(T²) 部分 + int8 K 反量化 4× 冗余
4. prefill 地板：mlp 已满（35 TFLOPS），gdn recurrent 已快，剩余在 attention
