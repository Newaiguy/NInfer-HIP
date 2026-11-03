# 🏁 项目收官文档 B25/FINAL：graph 白拿 +17%、43ms 完整分解、终态与重启路线（2026-10-09 深夜）

> **本文件是项目终点**：用户决定到此为止。本文档记录最终状态、两周全部成果、决定性实验数据、死路清单、留在代码里的工具、以及**如果将来重启从哪里开始**。上一份：`HANDOFF_B24_REVIEW_32K_BASE.md`（方法论修正）+ `HANDOFF_B23_SESSION_FINAL.md`。

## 一、用户决策背景（为什么开始、为什么结束）

- **为什么开始**：llama.cpp 同卡同模型只有 49.4 t/s，离 N 卡原版 NInfer（4090 = 280 t/s）差 5.7 倍。原作者沈三殊用 GPT/Claude 打磨原项目；本项目要在没有顶级模型辅助的条件下自研追差距。动机成立。
- **为什么结束**：两周达到 27.3 t/s（graph 口径），距 llama.cpp 49.4 还差 81%。剩余路线 = 内核级重写（对齐 llama.cpp mmvq GEMV / attention 重做），周级工作量、成功率不明。**理性止损**。
- **物理事实**：9070XT 带宽 644 GB/s vs 4090 的 1008 GB/s——"超越原版 NInfer"在这张卡上物理不可能；可追的极限 = llama.cpp 档（~80% 带宽效率 ≈ 50 t/s）。

## 二、最终状态（全部实测、可复现）

| 指标 | 起点（B18/B20 时代） | **终态** |
|---|---|---|
| int8 @32k decode | 11.8 t/s | **27.3 t/s（graph）** / 23.3（no-graph）|
| int8 @100k decode | NaN 坍缩 → 11.14 | **17.25 t/s**，无坍缩 |
| int8 cap75/55 | 偶发 "!" | **逐字稳定**（ctx≥512，graph 亦验证）|
| bf16 @32k | 15.1（低估账）| 21.99（int8 现已超过 bf16）|
| prefill @100k int8 | 846s（chunked 85min）| **328s** |
| GEMV 带宽 | 226 GB/s（v4）| **601 GB/s（v9+ks4，86% 无 LDS 天花板）**|
| attention/层 @8k | 0.53ms（2% 并行）| 0.23ms（per-warp split）|

构建链不变：`compile_one.py` → `swap_lib.py` → `set NINFER_NORDC=1&` + `link_exe.py` → `build\ninfer_mini_nordc.exe`。
**⚠️ 测试命令从此默认开 graph（去掉 `--no-graph`）**：`ninfer_mini_nordc.exe <模型> --ctx 34000 --kv int8 --ids ids_32768.txt --max-new 20`。

## 三、43ms 完整分解（今天最重要的方法论遗产）

用 `NINFER_SKIP_ATTN` / `NINFER_SKIP_GEMV` 诊断门控（已留在代码，默认关）+ wall-clock 实测：

| 组件 | ms/步 | 占比 | 证据 |
|---|---|---|---|
| GEMV + HADAMARD 旋转 | 16.2 | 38% | skip_gemv → 37.25 t/s |
| attention | 9.6 | 22% | skip_attn → 29.94 t/s |
| 其他（rmsnorm/append/残差/launch）| 13.9 | 32% | skip_both → 71.8 t/s |

**推论链**：
1. **attention 不是墙**——KV 只占每步字节 13%（bf16 vs int8 只差 6% 实证）。两周的 attention 主攻方向（满宽读三次失败）是被坏计时误导的错误优先级。
2. **graph 模式压掉 launch 开销 6.4ms（+17%）**——"其他"里一半是 launch/CPU 调度，llama.cpp 式的 graph 化正是解药，而引擎自带此模式两周未测。
3. 剩余理论空间：GEMV 16.2→12ms（4ms）+ attention 9.6→~2ms（需内核重写）+ 其他残差——**45 t/s 需要全部兑现，50 t/s（llama.cpp 档）是这张卡的合理极限**。

## 四、graph 模式（最大单日发现，两周教训的浓缩）

- 引擎自带 HIP graph（`decode_graph.cpp`，9 月就存在），**两周所有测试错误地全程 `--no-graph`，从未 A/B**
- graph：27.33/27.29 t/s（两次复现），cap75/55 逐字正确，route 显示 `route=small_t`（执行路径与 no-graph 不同）
- **教训（写给任何接手的人）：接手引擎先清点全部执行模式开关（graph/route/policy/env），逐个 A/B，再谈内核优化**

## 五、两周成果时间线（精简，全部有 .out 存档）

- **B20**：P2-2 实锤 gfx1201 原生支持 i8/fp8 WMMA（trap 是移植层缺口）；P2-1 矩阵单元 163.6 TFLOPS 健康
- **B21**：int8 @97k+ NaN 根因 = gfx1201 `rsqrtf(Inf)` 返回 NaN（CUDA 返 0）→ `rmsnorm_inv()` clamp 7 处，@100k 双验证
- **B22**：`mma_s8` 原生实现（NVIDIA m16n8k32 → 2×gfx12 k16 重打包，位精确）；int8 QK 全链路原生化（prefill -28%）；Vt padding 写 0（偶发 ! 根因关闭）；GEMV v9+ksplit 601 GB/s；计时系统证伪（event-pair 短 kernel 全失真）
- **B23**：Q staging 去重（每层一次 vs 每 CTA 5440 次/步）；per-warp split 重构（4 warp 各管一 split，Vt smem 删除）；@32k 18.49→23.5（no-graph 口径）
- **B24/B25（今天）**：B23 数字复验 ✓；cap ctx-256 边界定性（int8 量化边界，非回归，cap 验证必须 ctx≥512）；ASPM 关闭无效、双峰不存在（排除电源/驱动）；bf16 vs int8 KV 减半只兑现 6% → 墙不在 attention；K tile 满宽读第三次失败（-1.5%）；skip 门控分解 43ms；**graph +17% 白拿**

## 六、已证实 / 死路完整清单（防重蹈，按价值排序）

**有效**：
- ✅ graph 模式 +17%（免费，今后默认）
- ✅ mma_s8 原生 i8 WMMA（int8 QK 全链路）
- ✅ per-warp split + Q staging 去重 + padding 写 0（attention 并行度与正确性）
- ✅ GEMV v9（512B/指令）+ ksplit ks=4（bench 601 GB/s）
- ✅ rmsnorm_inv clamp（gfx1201 NaN 特性防护）
- ✅ wall-clock + skip 门控分解法（event-pair 计时已证伪，唯一可信手段）

**死路（勿再碰）**：
- ❌ attention K 满宽读：B22 两次（16B half-warp 2x + XOR swizzle）+ B24 一次（128B 真满宽 k_tile）全部失败——KV 只占字节 13%，杠杆本身错了
- ❌ ASPM 关闭：Windows powercfg 层面关闭后 23.26（无变化）——GPU 链路电源不由它控制
- ❌ decode 双峰（R9700 社区现象）：三次 23.3-23.5 无跳档，本卡不存在
- ❌ KV 减半作为提速手段：bf16→int8 只 +6%（KV 占比 13% 所限）
- ❌ GEMV pipe（寄存器 swap 流水）：222 vs 432 GB/s，寄存器压力反噬
- ❌ rocSPARSE/HIP 库级优化、ROCm 10.1 升级（Windows 独显仍非官方支持，维持 7.2）
- ❌ event-pair 计时：85µs kernel 报 0.07µs，引擎内所有 per-op 数字不可信

## 七、留在代码里的东西

1. **`NINFER_SKIP_ATTN=1` / `NINFER_SKIP_GEMV=1`**（decode_t1_wmma_launch.cu / ternary_dispatch.cpp）：诊断门控，把对应组件替换为 neutral/memset，用于 wall-clock 分解。默认关闭，不影响生产。
2. **K tile 满宽读**（decode_t1_wmma.cuh，kb 循环开头 k_tile 段）：no-graph 下 -1.5%，**graph 下未 A/B**。当前 27.3 的 exe 含此改动。若要回滚：删除 kb 循环内 k_tile staging 段 + QK 的 B 读改回 `cache_k` 直读（git 无版本管理，参照 B23 HANDOFF §二.4 描述的原始形态）。
3. 探针/工具（probe_rebuilt\）：`bench_gemv_wall.cu`（back-to-back 三墙隔离）、`bench_wddm_overhead.cu`（计时证伪）、`probe_mma_s8.cu`、`probe_attn_k_fullwidth.cu`（注意：event-pair 版本失真，勿直接引用其绝对数值）。
4. 模型 `E:\ninfer-models\Ternary-Bonsai-2-27B-ninfer-v3.ninfer`；ids `D:\ninfer-hip-migrate\ids_*.txt`；cap 任务 `milestones\20260928_decode26_prefill431\probe\tasks_capdiag.txt`（**验证用 ctx 512**）。

## 八、如果将来重启：从哪里开始（按账排序）

1. **graph 默认 + K tile graph A/B**：当前 exe 已是 graph+K tile；回滚 K tile 重测，若 +2% 以上则回滚
2. **GEMV 引擎侧 4ms**：16.2 vs 理论 12ms；对齐 llama.cpp mmvq-config-rdna4（128B cache-line tile + MMQ_ITER_K），这是到 50 t/s 的主路，也是最大工程量
3. **"其他"残差 ~7.5ms**：rmsnorm/append/残差小内核融合（64 层 × 4-6 个小 op）
4. **attention 9.6→2ms**：只有重写（small_t SIMT 路径 llama.cpp fattn-vec 化），性价比最低
5. **int4 iu4 k32**：KV 0.5B/维 + k32 双倍吞吐，精度门槛（E8 格点）未过，在 1-3 完成前不动
6. **MTP**：底数到 35+ 后才有意义（round 机制有 bug 待修）

## 九、一句话总结

**两周把一个"不可用（NaN 坍缩）"的移植带到"正确、稳定、27.3 t/s"，decode 翻 2.3 倍、prefill 快 2.6 倍，并留下一张完整的排错地图。** 没有追上 llama.cpp——差距在编排与 GEMV 内核的多年打磨，不在硬件（615 GB/s 探针实锤卡能打满），也不在方向（graph +17% 证明路一直都在，只是发现得太晚）。

> 模型 E:\ninfer-models\...；ids D:\ninfer-hip-migrate\；探针 probe_rebuilt\；完整决策链 = HANDOFF_MASTER + B21 + B22 + B23 + B24 + 本文件