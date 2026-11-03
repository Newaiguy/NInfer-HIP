# 🚀 交接文档 B21：P0-2 修复关闭 + B20 探针成果（2026-10-08）

> **本会话干了什么**：① 接手 B18 遗留的 int8 长上下文坍缩（"!!!!!!!!"），历经 ~25 轮跑测，**根因实锤并修复，双验证关闭**；② 完成 B20 两个架构复核探针（gfx1201 WMMA 支持 + 矩阵单元校准）；③ 黑屏之谜实锤（printf 洪水，非硬件）。上一份：`HANDOFF_MASTER.md`（总纲，仍然有效）。

## 一、一句话现状
**int8 KV 长上下文坍缩已修复**：根因 = gfx1201 `rsqrtf(Inf)` 返回 **NaN**（CUDA 返回 0）。修复 = `rmsnorm_inv()` clamp，已编译进 exe 并双验证（@95232 恢复正常文本、**@100000 正常生成 40 token**——修复前必坍缩）。引擎当前健康：int8/bf16 双路均可用，cap 回归通过。**下一步 = mma_s8 引擎实现（入口最清晰）或 P0-1 attention 满带宽（30 生死线主攻）**。

## 二、P0-2 根因与修复（已关闭，细节备查）
- **根因链**：int8 KV 量化误差长上下文累积 → 激活偶发巨值（间歇，起点漂移 93888/93977）→ rmsnorm `Σx²` 溢出 fp32 = Inf → `inv = rsqrtf(Inf/5120+eps)` = **NaN**（gfx1201 特性，CUDA 是 0）→ 整行输出 NaN → last_xf → logits 全 NaN → argmax 坍缩 token 0（"!"）
- **修复**：`ops/kernel/rmsnorm.cuh` 新增 `rmsnorm_inv(mean_square, eps) = rsqrtf(fminf(mean_square, 3.0e38f) + eps)`，替换全部 **7 处** rsqrtf（warp/cta/d128/d2048/generic + pack_tail + rope-d128）。溢出行优雅降级 ~0
- **验证矩阵**：int8 @95232 正常文本（logits 位模式 3039 种真实值）✓；**int8 @100000 正常生成 40 token** ✓；bf16 cap75/55 逐字 ✓；int8 cap55 逐字 ✓
- **证据全景**：`P02_EVIDENCE.md`（同目录）
- **观察项（非阻塞）**：int8 短上下文偶发异常 token（cap75 两次一次对一次 "!"）= 量化误差下采样分布变平，彻底消除需提升 int8 KV 精度（上游 x 巨值源头未根治，当前防护保证不坍缩）

## 三、B20 探针成果（开下一步的钥匙）
1. **P2-2：gfx1201 原生支持 i8/fp8/bf8/i4 WMMA**（探针 10 项全 PASS）。`mma_s8` trap 是移植层缺口。**mma_s8 实现参数**（probe_rebuilt\bench_wmma_i8_fp8_gfx12.cu）：
   - 内置：`__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(bool A_signed, V2i A, bool B_signed, V2i B, V8i C, bool acc_signed)` → V8i
   - **neg 标志 = 有符号开关且必须编译期常量**（signed int8 置 true；0xFE: neg=1→-2, neg=0→254）
   - i8 lane 布局与 bf16 实测布局**一致**（A: lane L<16→row L/k0..7；D 元素 j of lane L = D[j+8*(L≥16)][L%16]）
   - iu4 的 A/B 是单 i32（8 nibble/线程）；fp8/bf8 内置 `V2i,V2i,V8f`
2. **P2-1：矩阵单元健康 163.6 TFLOPS**（纯 WMMA 满占用），流式 bf16 GEMM 39.2 ≈ 引擎三元 35 → **墙在"权重→WMMA 碎片加载管线"**，prefill 提速正解 = GPUOpen wide-K 双 K 融合

## 四、环境与构建链（有变更，必读）
- **模型已拷到 E 盘**：`E:\ninfer-models\Ternary-Bonsai-2-27B-ninfer-v3.ninfer`（SHA256 与 S 盘一致；S 盘仍可用）
- 构建链不变：`compile_one.py <rel>` → `swap_lib.py <rel>` → `set "NINFER_NORDC=1"` + `link_exe.py` → `build\ninfer_mini_nordc.exe`
- ⚠️ cmd 里 `set X=1 &&` 带尾随空格（值='1 '）会链到 ninfer_mini.exe；必须 `set "NINFER_NORDC=1"` 或 `set X=1&&`
- ⚠️ 链接前杀 ninfer_mini_nordc 进程（permission denied）
- CLI：`ninfer_mini_nordc.exe <model> x --ctx N --ids ids_N.txt --max-new M --kv int8|bf16 --no-graph`；**--ctx 必须大于 ids 数**（否则 finish=2 ContextCapacity）；cap 任务 = `--tasks milestones\20260928_decode26_prefill431\probe\tasks_capdiag.txt`
- ids 文件前缀一致：92160 ⊂ 95232 ⊂ 97280 ⊂ 100000（D:\ninfer-hip-migrate\ids_*.txt）

## 五、⚠️ 探针纪律（本会话血泪，勿重蹈）
1. **禁止设备端 printf 洪水** → GPU 驱动 TDR 黑屏（4 次黑屏全因于此，非硬件！开侧盖散热是误判）
2. **禁止 hipMemcpyFromSymbol 传"符号+偏移"指针**（读回垃圾 0x7FC00000 → 假 NaN，误导定位 2 天）；正确做法 = hipMalloc buffer + 普通 hipMemcpy
3. 诊断数据一律 device buffer 累积、跑完 host 一次性读回；**打印必须 atomicCAS 门控**
4. 现存探针（都已进 lib，NINFER_NAN_TRIAGE=1 门控）：`ops/common/nan_triage_probe.cu`（per-tag 首触发 scan + nan_count 带 max|x| 统计 + report）；text.cpp 的 layer-nan 打印（is_last chunk）与 final_hidden/logits dump（NINFER_DUMP_LAYERS=<prefix>，写 <prefix>_final_hidden.bin / _prefill_logits.bin；**勿与 NINFER_DEBUG_LAYERS 同开**——那会每 chunk 写 hidden 共 60GB）
5. 长跑（14 分钟）轮间留冷却；黑屏后先查事件日志 kernel-power 41

## 六、下一步（按优先级，直接开干）
1. **mma_s8 引擎实现**（§三参数齐全）：在 `ops/common/mma.cuh` 按 `mma_bf16_hw` 同款重打包实现 `mma_s8`（替换 trap），int8 KV 的 QK 走原生 i8 WMMA（MMA 数减半）；验证 = int8 cap 逐字 + @95232 不回归
2. **P0-1 decode attention 满带宽读 KV**（30 生死线主攻，见 HANDOFF_MASTER §十）：KV 布局 cache-line 满宽读、消 int8 K 反量化 4× 冗余、GQA 6 行特化
3. P2-1 后续：三元 GEMM wide-K 双 K 融合（prefill 主攻）；P2-3 prefill attention flash 化；P3 MTP
4. 观察项：int8 短上下文偶发 token（§二观察项）

## 七、已证明死路（勿重蹈）
- "gfx1201 无 int8 WMMA"（❌ 已证伪，硬件支持）
- "35 TFLOPS = 矩阵峰值"（❌ 已证伪，矩阵单元 163.6）
- 探针 printf 洪水 / hipMemcpyFromSymbol 数组指针 / 无冷却连跑
- kv-dtype fp8/int8/nvfp4/k8v4 旧 decode 路径慢（int8 新路已修通）、MTP round、探针对齐、8 行/CTA

> 模型 E:\ninfer-models\...；ids 在 D:\ninfer-hip-migrate\；探针/脚本在 probe_rebuilt\；全链证据 P02_EVIDENCE.md
