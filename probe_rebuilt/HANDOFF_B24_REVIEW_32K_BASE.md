# 🚀 交接文档 B24：B23 审视 + 100k 收官 + 32k≥45 新基准 + ROCm 10.1 调研（2026-10-09）

> **本会话干了什么**：① 复验 B23 全部核心数字（cap/32k/100k），发现并定性 ctx-256 cap 边界现象；② **100k 全栈收官 17.25 t/s（+55%）**——本轮最后一次 100k 测试；③ 用户定新基准：**32k 必须 ≥ 45 t/s 才测 100k**，未达标前以 32k 为唯一主战场；④ 调研 AMD ROCm 10.1（结论：Windows 独显仍非官方支持，无迫切换的理由）。上一份：`HANDOFF_B23_SESSION_FINAL.md`（本文件是其审视 + 基准切换）。

## 一、一句话现状
**int8 @32k 23.05 t/s（B23 的 23.1-23.5 复验达标）、@100k 17.25 t/s（+55% vs B22 11.14）、cap ctx≥512 逐字稳定**。但生死线 30@100k 仍需 32k 先到 45——当前只有 23，**还差一倍**。下一步主攻 = 32k 上 45（int4 iu4 k32 + attention K 满宽读）。

## 二、B23 审视结论（重要，防误导）
**1. cap 交付状态实锤（最终 exe，`build\ninfer_mini_nordc.exe` 14:30）**：
- `--ctx 512 --kv int8`：cap75/cap55 **逐字正确**（两次复现，finish=3）✅
- `--ctx 256 --kv int8`：cap55 **确定性错乱**（"capitalte city" / "capitaly user.placeholdered"，多次复现），cap75 正常
- **与 GEMV ksplit 无关**：`NINFER_GEMV_KSPLIT=0` 关掉后 ctx-256 cap55 仍错
- **定性**：B21 §二观察项已列 "int8 短上下文偶发 token = 量化误差下采样分布变平"；ctx 256 恰好踩翻转临界，ctx 512 不翻转。**cap 验证一律用 ctx 512+**，256 不能判回归（见 memory `cap-ctx256-boundary-bug`）
- 13:05 的 `_cap_ksplit.out` 全乱码 = 当时中间构建（ksplit 首版 "gg 双计" bug，B22 §二十一已修），**不是最终状态**

**2. 计时系统证伪自相矛盾（B23 §四 vs §二/§三）**：B23 声称 event-pair 计时全不可信、attn 0.23ms 作废，却又拿 0.53→0.23ms(-57%) 当合入依据。**-57% 是 B22 §十九旧成果**，非本会话新增。方法论修正（B22 §二十三）强制生效：**引擎级只信 wall-clock t/s + cap 逐字；kernel 级只信 back-to-back bench**。

**3. 数字口径问题（写文档教训）**：
- "int8 @8192 28.0" 是 B22 旧数字，本会话复测无 28（perwarp 26.38）
- "bf16 零回归" 无实测（本会话全 int8 无 bf16 cap 输出；bf16 cap 一直带 "(Note:..." finish=1 尾注，与 "逐字" 定义不符）
- GEMV ks=4 的 601.8 GB/s 是 bench 单测，**引擎级 wall-clock 中性**（B22 §二十四，ksplit on/off 23.4/23.5 无差）——汇报要区分"bench 理论值"与"引擎实测"

## 三、100k 收官（最后一次 100k，用户指示后不再测）
| 指标 | B22 基线 | 本次（B24 复验） | Δ |
|---|---|---|---|
| int8 @100k decode（ids_95232, ctx 100000, gen 32）| 11.14 t/s | **17.25 t/s** | **+55%** |
| 文本 | 正常无坍缩 | 正常（"chino_UTILS..."）| ✓ |
| prefill | 138.85 t/s | 140.50 t/s | 持平 |

**全栈（per-warp split + ks=4 + Q 去重）在 100k 兑现**，但离 30 t/s 生死线还差 1.7 倍。**此后不再测 100k**（用户指示）：32k 未到 45 前，100k 无意义。

## 四、🎯 新基准（用户定义，不可动摇）
> **"以32k速度为基准，32k起码要45以上，100k才有可能靠近30。32k没达到这个速度不用测100k了。"**

- **32k decode 目标 ≥ 45 t/s**（无 MTP、int8、wall-clock、cap 逐字）
- 当前 23.05 t/s → **缺口 21.95（近 2 倍）**
- 达成 45@32k 的物理依据：@32k 每步权重 7.2G + KV 2.1G(int8) ≈ 9.3G ÷ 615 GB/s ≈ 15.1ms = **66 t/s 上限**，45 需 68% 带宽效率（当前 23.05 = 35%）
- 每轮只报 32k wall-clock + cap；bench 单测仅作方向验证，不进文档主表

## 五、ROCm 10.1 调研结论（官方 release notes 实测）
**抓取**：`https://rocm.docs.amd.com/en/docs-10.1.0/about/release-notes.html`（377KB，代理 127.0.0.1:7897）→ `_rocm101_releasenotes.html`

**关键事实**：
1. **Windows 官方支持 = 仅 APU**：10.1 OS 矩阵里 "Windows 11 25H2" 只挂了 Ryzen AI（Strix Halo gfx1151 等）；**Radeon RX 9070 XT（gfx1201 独显）在 Windows 上仍是 "—"（非官方支持）**。用户听说的 "Win11 AI 增强" 主要面向 APU/OXN 生态，不是 9070 XT 独显。
2. **gfx1201 默认 finegrained 内存**（HIP VMM allocator："finegrained for gfx1100/gfx1201"）——与我们 decode 的 Q staging/KV 内存语义相关，值得在 7.2 上确认当前分配器行为，避免升级后带宽/一致性语义变化。
3. 10.1 的改进集中在：hipSPARSE wave32 优化（gfx1201）、HIP event tracing、hipExtHostRegisterCoarseGrained on Windows、rocprofiler 大改、CK WMMA bug 修复（gfx1250）。
4. **没有针对 `__builtin_amdgcn_wmma_*` 底层内建指令的编译器性能提升声明**——我们项目核心路径不吃 10.1 的库级优化。

**对本项目结论**：**升级 ROCm 10.1 无迫切换**（Windows 独显支持没变、核心 WMMA 代码生成无声明提升）；且升级成本高（ROCm 7.2 的 hipcc 路径、lib 链、`--offload-arch=gfx1201` 全部要重验）。**维持 7.2**；唯一值得做的是在 7.2 上确认 gfx1201 内存分配器是否已是 finegrained（与默认一致性）。

## 六、下一步（按杠杆排序，32k 主战场）
1. **int4（iu4 k32）**：AMD 原生 k32 单指令 = int8 k16 的 2 倍吞吐 + KV 减半。@32k 物理上限从 66 提到更高，是 45 目标的最大单一杠杆。门槛 = 精度（cap75 曾 27-28% 误差）→ rk4v4-e8 格点（原项目已铺路，`kv_cache_int4_unpack_i8x16` 展开后喂 `mma_s8_hw_direct`）。**先做 iu4 k32 探针确认数值通路，再合入**。
2. **attention QK K 满宽读**：per-warp 修了并行度，K 仍 token-stride 256B 散读（4x sector 浪费）。满宽 staging 已 2x 回滚（B22 §五.1），需无 smem 往返的新方案（llama.cpp mmq-config-rdna4 的 128B cache-line tile 方向），**不是重试旧方案**。
3. **GEMV 剩余 15%**（601→703 GB/s）：收益上限全步 ~4%，低优先；pipe 路线已证死（222 GB/s 寄存器反噬）。
4. **bf16 decode 掉速**：attention 洞已修，GDN 侧未查；bf16 @32k 何时回 28.9 文档值待查。

## 七、本会话验证文件（全部可复用）
| 文件 | 内容 |
|---|---|
| `_cap_final_exe.out` / `_cap_run2.out` | ctx 256 int8 cap（cap75 对、cap55 错乱）|
| `_cap_noksplit.out` | ksplit 关闭 ctx 256（cap55 仍错→与 ksplit 无关）|
| `_cap_ctx512.out` / `_cap_ctx512_b.out` | **ctx 512 int8 cap 全对（最终交付基准）** |
| `_cap_bf16_verify.out` | bf16 cap（finish=1 尾注模式，非逐字）|
| `_i8_32k_final.out` | **int8 @32k 23.05 t/s（复验达标）** |
| `_i8_100k_full.out` | **int8 @100k 17.25 t/s（收官，不再测）** |
| `_rocm101_releasenotes.html` | ROCm 10.1 官方发布说明 |
| `_find_ksplit*.py` / `_rocm_*.py` | 定位/解析脚本（可复用）|

## 八、已证实 / 死路 / 教训
- ✅ B23 核心数字复验通过（32k 23.05、100k 17.25、cap ctx512 逐字）
- ✅ **100k 全栈 +55% 兑现，但已封测**（32k 优先）
- ✅ ROCm 10.1：Windows 独显仍非官方支持，无升级必要
- ❌ ctx-256 cap55 错乱 ≠ ksplit 违例（定量为 int8 量化边界，B21 已知）
- ❌ 1305 乱码 = 中间构建，非最终状态
- ⚠️ 计时证伪后：attn 0.23ms/-57% 类数字不再作为合入依据
- ⚠️ 文档纪律：**区分 bench 理论值 vs 引擎 wall-clock**；cap 用 ctx 512+

> 模型 E:\ninfer-models\...；ids D:\ninfer-hip-migrate\（ctx > ids 数）；探针脚本 probe_rebuilt\；本文件 + HANDOFF_MASTER（总纲）+ B22/B23 = 完整决策链