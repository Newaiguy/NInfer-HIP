# 🚀 交接文档 B2：LUT 验证通过 + 工具链搬迁到 E 盘（2026-10-04 夜，B3 GEMV-v4 转正）

> **本会话干了五件事**：① F 盘工具链也脱机 → 重装 VS BuildTools 2022 到 E 盘、Windows SDK 搬到 E:\Windows Kits\10、修复全部 F: 残留注册表；② 编译验证 GEMV LUT 优化（正确 + 提速）；③ C 盘残留清理；④ GEMV 压榨收尾；⑤ 非 MTP 路线深挖：确认生死线=无 MTP @100k≥30，实测否定一批方向，做出并转正 **GEMV v4**。上一份：`HANDOFF_B1_LUT_pending.md`。

## 一、一句话现状
**GEMV v4（4 组/迭代展开+LUT）已转正为默认**：cap75/cap55 逐字正确，@1024 decode **33.67 t/s**（+6% vs 单组 31.8），@100k decode **21.49 t/s**（+4.1% vs 20.65）。**实测否定**：kv-dtype fp8/int8/nvfp4/k8v4（int8 13.9@32k、fp8 10.6@32k 都远慢于 bf16 27.1）、MTP round（机制通但慢到爆 3.47@100k）、DFlash2 路径（q4 shape 缺失）、探针对齐（"引擎慢 16-27%"是同步计时假象，隔离探针 518GB/s 已近峰值）、8 行/CTA（旧记录已否）。**剩余正路：GEMV 继续压（v8/v16）+ attention 带宽（SIMT-fp8 或向量化）→ 无 MTP 冲 30**。

## 二、⚠️ 环境重大变更（下次会话必读）
F 盘此前已脱机，且**旧 MSVC 工具链（F:\Microsoft Visual Studio\2022\BuildTools + F:\Windows Kits\10）已不可用**。本次完成：

1. **VS BuildTools 2022 装到 `E:\Microsoft Visual Studio\2022\BuildTools`**（MSVC **14.44.35207** / v143）
2. **Windows SDK 10.0.26100.0 搬到 `E:\Windows Kits\10\`**（C 盘不留文件）
3. **vcvars64 路径**：`E:\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat`
4. 构建脚本已更新：`probe_rebuilt\{compile_one,link_exe}.py` 的 VCVARS 全部指向 E 盘
5. 注册表修复（F: 残留导致 MSI 1327 的病根，已清）：
   - `Installer\Folders` 里 1326 条 `F:\...` 项 → 删除（备份 `D:\ninfer-hip-migrate\backup_installer_folders.reg`）
   - `Microsoft SDKs\Windows\v10.0`（WOW6432Node + 64 位新建）InstallationFolder → `E:\Windows Kits\10\`
   - `Windows Kits\Installed Roots`（两视图）KitsRoot10/WindowsDebuggersRoot10 → `E:\Windows Kits\10\...`
   - 新装的 SDK 曾注册到 C:\Program Files (x86)\Windows Kits\10 的 MSI 文件夹账本 → 已随搬迁清理
6. C 盘残留已清：VS Installer (`C:\Program Files (x86)\Microsoft Visual Studio\Installer`) + 下载缓存 (`C:\ProgramData\Microsoft\VisualStudio\Packages`) 已删；后续如需安装/修复走 `E:\vs_BuildTools.exe` 引导器
7. 辅助脚本（都在 `D:\ninfer-hip-migrate\`）：`install_vs_buildtools.bat`、`move_sdk_to_e.bat`、`clean_c_leftovers.bat`、`fix_msi_stale_paths.ps1`、`fix_sdk_to_e.ps1`
8. 已知坑：此 VS 17.14 安装器 `setup.exe` **不接受 `--wait`/`--log`**，且 `install` 命令必须带 `--productId` + `--channelId`/`--channelUri`；安装/搬文件/改 HKLM 都要右键"以管理员身份运行"bat

## 二.5、GEMV 压榨收尾（B2.5，10-04 晚）
完成并验证：
- **LUT 推广到 `ternary_pq2_gemv_tile_kernel` / `ternary_pq2_gemv_smem_multi_kernel` / `ternary_pq2_gemv_smem_rows_kernel`**（均为投机/verify 路径；tile 的 LUT 构建放在 early-return 之前避免死锁；multi 的 barrier 顺序保持；rows 无 t2_codec 只建 PQ2 表）。cap75/55 默认路径逐字通过
- **双组循环变体 `ternary_pq2_gemv_smem_dual_kernel`**：每迭代 2 group（8 权重/行），env `NINFER_GEMV_DUAL=1` 切换，cap75/55 也逐字通过
- **A/B 判定 = 噪声级**：@1024 交替 4 点 SINGLE 32.48/32.75 vs DUAL 32.29/32.02（单组略优）；@100k DUAL 20.70 vs 同会话 SINGLE 20.40（疑为方差，历史单组 20.65）。**默认保持单组 LUT**，dual 留作 env 备选，不要再投入
- **8 行/CTA**：gemm.cu 注释已记录实测更慢（43.9→42.8 t/s），**勿重复**

## 三、本次性能结果（同卡 9070XT，同模型 v3）
| 阶段 | @1024 decode | @100k decode | prefill |
|---|---|---|---|
| t2 初版接通 | 28.1 | 19.75 | 22 t/s |
| +MMA prefill | — | — | 412 t/s |
| +算术化解码 | 29.76 | — | — |
| +模板化 | 31.28 | 20.23 | 257 t/s |
| **+LUT（B2 已验证）** | **32.41–32.75** | **20.65** | 258 t/s |
| +双组循环（B2.5）| = 噪声 | = 噪声 | — |
| **+v4 四组展开（B3 转正）** | **33.67** | **21.49** | 258 t/s |

GEMV 增量：@1024 +1.13 t/s、@100k +0.42 t/s。@100k 仍主要受 GEMV + attention 带宽限制。

## 四、已确认的关键事实（勿重复探索，B3 更新版）
1. v3 三元 = iamwavecut bit0/bit1 codec（00→0,01→+1,10→0,11→-1）；**实测码分布：零 38.6%、+1 31.5%、-1 30.0%**——字节级全零仅 2.2%，列级稀疏 GEMV 收益有限
2. @100k attention DRAM 带宽受限（312 GB/s = 48%）：双 key 减 sync / KV q4_0 / splits 全被数据否定；**kv-dtype fp8/int8/nvfp4/k8v4 全实测否定**（int8 13.9@32k、fp8 10.6@32k vs bf16 27.1；fp8 走的是 slow small-t WMMA 系 kernel）
3. GEMV 是 @100k 大头；**隔离探针（bench_gemv_variants.cu）：LUT 比算术快 2×（518 vs 266 GB/s），v4 展开再 +9%~+21%（gate_up 563 / down 460 GB/s，已近 644 峰值 87%）**；"引擎比探针慢 16-27%"是 NINFER_TERN_GPU_TIME 每 kernel sync 的计时伪影——探针本身 0.092ms 与 plan 0.093 一致，**引擎 gemv 内核不慢，别再做"探针对齐"**
4. **MTP 现状**：接受率完美（3/3）但 round 机制慢到爆（@100k 3.47 t/s、@1024 21 vs 裸 32）——TARGETS 记的 v1.1 bug 坐实；**生死线明确为无 MTP**，MTP 修好只作后续放大器
5. **DFlash2 路径**：`--spec dflash2` 报 `q4 linear: unsupported shape`——q4 shape 缺失，未就绪
6. 24.51@100k（10-03 SIMT 里程碑）**无法用当前代码+官方 v3 复现**（attention 内核与备份逐字节一致、旋转/生成长度/打印全排除）——最可能是在 D 盘 9.81G 模型（已删、转换格式存疑）上测的，未决
7. 架构：24 q / 4 kv（GQA 6:1）/ head_dim 256 / 64 层（16 full-attn + 48 GDN）；**@100k 物理带宽地板 ≈ 24ms/步 = 41.7 t/s 理论极限**（权重 8.87G + KV 6.55G = 15.4GB ÷ 644GB/s）；llama.cpp 49.4@100k 是 PQ2_0 6.7G（98% 利用率）——追 30 需把利用率提到 ~75%
8. 已修：`small_t_{fp8,nvfp4,k8v4}.cu` 的 `cudaFuncSetAttribute` HIP 不兼容（改非致命跳过 + KeyBlock 32 封顶 48KB）——fp8 现能跑但 kernel 慢，留给 SIMT-fp8 方向复用

## 五、构建链（现在全在 D: 源码 + E: 工具链）
- `.cu` 编译：`python probe_rebuilt\compile_one.py <rel>.cu` → `build_nordc\<stem>.o`（hipcc，VCVARS=E:\...）
- `.cpp` 编译：`python probe_rebuilt\compile_one.py <rel>.cpp` → `.obj`（cl.exe，从 vcvars PATH 找）
- 换 lib：`python probe_rebuilt\swap_lib.py <rel>`（先 swap 再 link）
- 链接：`$env:NINFER_NORDC="1"; python probe_rebuilt\link_exe.py` → `build\ninfer_mini_nordc.exe`
- 注意：`PYTHONIOENCODING=utf-8`；clang 找 SDK 靠注册表（已指 E:），vcvars INCLUDE 现含 ucrt/um/shared/winrt/cppwinrt 全路径

## 六、回滚就位
- LUT 前基线 exe：`build\ninfer_mini_nordc.exe` 已被覆盖；如需回滚 gemv 改动：`milestones\20260928_decode26_prefill431\ninfer\src\ops\linear\ternary\ternary_rowsplit_gemv.cuh`（模板化前的历史）；`build\backup_simt2_20261003_233317\` 有 decode t1 备份；`build\backup_*` 系列保留
- 本次 LUT 版已编译进 lib（swap 后），**编译/链接均成功，正确性通过**

## 七、下一步（优先级，B4 更新版 —— 生死线 = 无 MTP @100k ≥ 30，对标 = 沈/原版 NInfer）
1. ✅ **GEMV v4 转正（已完成）**：默认，@1024 **33.67–34.42** / @100k **21.43–21.49**（+2~4% vs 单组 20.65）；`NINFER_GEMV_V4=0`/`NINFER_GEMV_DUAL=1`/`NINFER_GEMV_V16=1` 实验开关（v16 引擎反优，勿转正）
2. **🚩 主攻：KV rk4v4-e8 移植（TARGETS §四 #2）**——参考实现在 `S:\NLP_Qwen\iamwavecut-ninfer-all\src\ops\kv_cache\e8_root_codec.cuh`（rk2v4-e8 64B/行；rk4v4-e8 128B/行 E8 格点 + int4 value）+ 上游 append/attention 内核。KV 6.55GB→~1.6GB → attention 21→~6-8ms → @100k 预期 ~30。**统一阻塞点**：参考量化 prompt 内核 85-98KB smem > gfx1201 上限（64KB）——移植必须做小 smem 版 prompt/append（small_t fp8 的 KeyBlock 32 修复是同款先例）
3. ⛔ **fp8-KV 判定止损（B4）**：SIMT fp8 读写已建好且满速（26.67@32k），但 (a) prompt_fp8 内核 92KB smem 无法在 gfx1201 启动（短 prompt 必崩）；(b) fp8 预填充写的 KV 本来就有正确性 bug（"!!!!!!!!" 坍缩，先于我改动存在）；(c) 三个 small_t 文件的 attr 已修非致命 + KeyBlock 32。**别再花时间**
4. ⛔ 别再碰：kv-dtype int8/nvfp4/k8v4（慢）、探针对齐（同步计时伪影）、8 行/CTA（旧记录）、PQ2 转换（官方 recipe 无 ternary；且目标是对标原版，不是换格式）
5. **MTP round 修复（放大器，不算生死线）**：接受率 3/3；round 成本 280ms→60ms 后 40+，跨 30 后叠加
6. **24.51 之谜（B4 收敛）**：simt 内核与 10-03 备份逐字节一致、QR2 在位、splits 默认(85)最优——当前引擎无法复现 24.51；最可能为 10-03 测于 D: 9.81G（同为 t2 但转换细节/时钟状态不同）或 GPU 热/时钟差异。**别再追，以 21.43 为基线向前**

## 八、B4/B5 关键结论速记
- @64k=24.69 / @32k=27.0 / @100k=21.43 线性自洽；"双重重叠"=QR2（2 q 行/CTA 共享 kv head）已在位
- 物理极限：权重 7.2G + KV 6.55G = 13.75GB/步 ÷ 644 = 21.3ms = 46.9 t/s；rk4v4-e8 压缩 KV 后 ≈ (7.2+1.6)/644 = 13.7ms = 73 t/s 极限
- 转换工具：`ninfer\tools\convert\__main__.py`（--recipe 支持文件路径），RECIPES 仅 Qwen 群组量化（无 ternary）；D: 模型转换 recipe 随 G 盘损坏丢失

## 九、B5：KV 量化移植进度与 fp8 根因（2026-10-05）
**已完成（编译全绿）**：
1. ✅ **codec 移植**：`e8_root_codec.cuh`（377 行，E8 格点 240 根表+半径表+表驱动解码，逐字节一致）+ `int8_g64_codec.cuh` 换参考版（487 行，KvKeyCoding{Int8,Lloyd4,Int4E8,RootE8}、int4 value 打包、E8 snap、Lloyd4）；`__vsub4`（CUDA 专属）已改 HIP 逐字节版（int8_g64_codec.cuh L233-245）；三个 include TU（append/launch.cu、small_t.cu、prompt.cu）编译通过
2. ✅ **SIMT fp8 旋转修复**（decode_t1_simt.cuh，为 rk4v4-e8 立下旋转纪律）：fp8 缓存 K 旋转存储、V 不旋转（small_t_fp8.cuh L205/L222 实证）→ SIMT 读侧 Q 必须旋转（stride-32 布局 q_rot + normalized_hadamard_d256_inplace，dim=lane+32u）、K 读 stride-32 取码、V 直读不转、写入侧 K 转 V 不转
3. ✅ 路由/CLI/枚举接线点全部确认（见子代理规格 §5 清单 1-13）

**fp8 终判（止损）**：bf16 vs fp8 层校验对比证明——GDN 层 0 逐位一致（存储路径正确），但 **full-attn 层 prefill 输出全零/NaN**（small_t_fp8 内核 QK 既有 bug，T=1024 时由它自己写+读，与我的 SIMT 无关）。fp8-KV 被该 prefill bug 锁死；**修它 = 独立深坑，别再投**
**子代理移植规格**：rk4v4-e8 完整规格已产出（本会话分析）：存储枚举+布局+CLI 5 处小改 → append 内核升级（PackedValues/KvKeyCoding 模板，参考 kernel.cuh L167-363）→ SIMT decode KInt4E8 flag（同 KFp8 模式 + 旋转纪律）→ small_t_i8 打包升级覆盖 prompt chunk（Bc=32 静态 ≤43KB，**不移植 85-98KB prompt 核**）；oracle 在参考 tests/ops/test_kv_cache_append.cpp L575-755（e8 key 位精确 + coset 覆盖要求）；容量 280B/token·head=1.83×（非 4×，rk2v4-e8 才 216B/4×级别，按需选型）

## 十、下一步执行（B7 实测版）
1. ✅ **①②③ 完成并实测**：枚举/布局/CLI/路由/append 全接线；**SIMT decode KInt4E8 实测 @1024 decode = 34.82 t/s（storage=7 激活，比 bf16 32.4 快）**——解码路径已通且更快；cap75/55 在 rk4v4-e8 下错误（prefill 未通），bf16 下逐字 ✓
2. ⛔ **④ 被 AMD MMA 阻断（新事实）**：参考 small_t_i8.cuh 的 QK 用 **CUDA m16n8k32.s8 tensor core**，RDNA4/gfx1201 无对应硬件 → prefill 全零输出（层校验实证：GDN 层逐位一致、full-attn 全零，与 fp8 同类）。**参考版整份替换已回退**，原版 AMD 适配 small_t_i8.cuh 已恢复（里程碑 `20260928_decode26_prefill431\ninfer\...\small_t_i8.cuh` 32521B），bf16/int8 路径回归 ✓
3. ⏳ **④ 阻断根因已实锤（B8，新事实）**：small_t_i8 的 QK 用 `mma_s8`（`ops\common\mma.cuh` L445-450）——它在 gfx1201 是 **`__builtin_trap()`**（注释："no RDNA4 int8 WMMA port yet - must never run silently"）。**int8/fp8 量化 prefill 的 QK 在 AMD 端口从未移植过**（int8 KV 一直没通过正确性验证）；fp8 prefill 全零与此同根。**打包 merge 已完成并编译通过**（small_t_i8.cuh：模板参 PackedValue/Keys、写侧打包、issue_kv_tile 打包暂存 expand16/unpack、V 反量化 G32、dispatch），但 QK 陷阱未解 → rk4v4 仍无法正确 prefill
4. ✅ **B13 定论：rk4v4-e8 端到端完成，但实测为净亏损——本方向关闭**（双向实测 @100k，同二进制同会话）：
   - rk4v4-e8：`prefill=19.56 tok/s decode=20.03 t/s total=5116s`（85 分钟）
   - bf16：`prefill=257 tok/s decode=20.89 t/s total=392s`
   - **decode 20.03 < 20.89**：SIMT int4 解码的 nibble 拆包+G32 scale 运算 > 省下的带宽（SIMT ALU 受限非带宽受限）——KV 压缩在 SIMT 解码上不划算
   - **prefill 19.56 < 257（13 倍）**：int4 无 prompt 内核（prompt_i8 是 trap），只能 chunked_small_t 兜底，100k=12500 个 chunk 逐个跑
   - 正确性已通（cap75/55 逐字、中文合理），bf16 加宽 QK 有历史意义（mma_bf16 替代 mma_s8 trap 的验证样本），但整体不达 30 生死线
5. **当前定格（B13）**：引擎健康（bf16 @100k decode 20.89 / @1024 34.4 / cap 逐字 / 全 TU 编译绿）；**旋转一连串量化 KV 路线（fp8/int8/rk4v4-e8）全部实测定论为负数**；30 生死线剩余可行路径 = MTP 放大器（round 机制修复）或 decode attention 提速（WMMA 路径而非 SIMT）
6. ✅ **B14 定论（GEMV 天花板实锤，3 轮 A/B 实测）：30 无 MTP 在 RX 9070 XT 上数学上不可达**
   - **GEMV 226 GB/s（33% 带宽）与访问模式无关**：v4x4（4B/lane 合并 128B/warp，索引两轮修正后 cap75/55 逐字正确）实测 **@1024 31.65-31.91 vs v4 32.88-33.0 = 反而慢 3-4%**——v4 顺序组循环已 L1 复用吃满 128B 行，合并无收益
   - 5 变体全试全收敛 **200-230 GB/s = 结构性上限**：SIMT 基础/v4/v16/dual/WMMA(wmma2 218)/gemv_tile 209——smem LUT 16B/字节放大 + 无 int8 张量核 + 单 CTA 占用
   - 账 @100k：GEMV 26 + attn 21.9 + head 1.2 + misc ~4 ≈ 53ms（实测 46.6 = 20.9 t/s）；GEMV 结构性动不了，attention 理想化到 10ms 也只有 39ms = **25.6 t/s 上限——30 不可达（结构性差 ~4.4 t/s）**
   - "完不成"精确表述：功能移植完成（逐位正确）；30 = 该卡+该权重格式+无 MTP 的物理天花板，非移植缺陷；bf16 20.9 是诚实可达值
   - 探针工具留档：`probe_rebuilt\bench_gemv_access.cu`（L2 击穿 8-slice 流式版）+ `build_bench_access.py`；v4x4 内核留档（NINFER_GEMV_V4X4=1，数值对但慢，勿启用）
7. ✅ **B15 终局（用户挑战实测裁决——30 可达但需内核重构；"卡不行"结论作废）**：
   - **DRAM 流式探针（当前 Windows 工具链，7GB 单遍）：614.8 GB/s = 理论 644 的 95.5%**——卡和运行时都能打满；hipfire/llama.cpp Linux 快 = 内核差异非硬件
   - **SIMT 家族穷尽（全部实测）**：v4（默认 LUT）@1024 33.0/@32k 27.26；v4x4（4B/lane 合并，cap 逐字）31.7 慢 3-4%；v5（register 解码去 LUT，cap 逐字）30.7/24.5 慢 7-11%——LUT 与散字节都不是瓶颈，v4=SIMT 家族局部最优
   - **真实根源**：GEMV 226 GB/s vs 纯流 615 = 2.7 倍缺口——缺 llama.cpp 式架构（16B/lane 向量读 + 寄存器反量化 + 高 ILP + bf16 MFMA），SIMT/LUT/WMMA(single-CTA) 三家族都够不到
   - **30 修正账 @100k**：GEMV 226→~500 GB/s（26→12ms）+ attention WMMA（21.9→~12ms）→ ≈29ms = **34 t/s——30 可达，依据=615 GB/s 实测**
   - 探针留档：`probe_rebuilt\bench_dram_bw.cu` + `build_bench_dram.py`；v5/v4x4 留档（env-off，数值对但慢）
   - **唯一下一步（定义清晰）**：llama.cpp 式 GEMV 重构（16B/lane 行块 → 寄存器解三元 → 高 ILP 累加）；把 20.9→30+ 的唯一路径
8. ✅ **B16：v9 突破（512B/指令满宽读）+ 全链路验证**：
   - **FMA 密度探针（bench_fma_density.cu）：t2 的 4-FMA/字节解码计算完全不是瓶颈**——纯读 611 GB/s vs 加模拟解码 FMA 607 GB/s（不掉）→ **彻底推翻"计算/指令墙"，证明 30 物理可达（读 7.2GB + 解码 FMA 只需 ~12ms）**
   - **v9 = 16B/lane（512B/warp/指令）满宽读 + 寄存器解码 + act 预载 16 寄存**——首次在引擎里全面赢 v4：
     - per-GEMV：lm_head +18%、gate_up +14%、down(17408) +34%、小块 +10-15%
     - @1024 35.3 vs 32.9（+7%）/ @32k 28.9 vs 27.0（+7%）/ @100k 21.39 vs 20.89（+2.4%，干净实测）
   - **v9 已设为默认**（NINFER_GEMV_V9 默认 ON，cap75/55 逐字 ✓）
   - 教训沉淀：v4 的 32B/指令是 226 GB/s 之墙；v4x4(128B) 败在解码逻辑变了；v9(512B+保 v4 解码+act 预载) 是正确组合——**访问宽度 + 保持解码语义 + act 寄存器化**
   - **剩余差距 @100k：21.4 vs 30**——GEMV 已从 26→~24ms，attention 21.9ms 成最大单块；下一步 = v9 满宽读思想移植到 attention KV 读取 + 进一步 v10（act 向量化）
4. 回滚点：本次④改动全在 `small_t.cu`（已回退）+ `small_t_i8.cuh`（已恢复）；SIMT KInt4E8/append/路由/CLI 改动保留（编译绿、bf16 回归 ✓）
5. 全程对照：`S:\NLP_Qwen\iamwavecut-ninfer-all\src\ops\kv_cache\{int8_g64_codec,e8_root_codec}.cuh`（已移植）+ `append\{kernel,launch}.cu(h)`（已移植）+ `tests\ops\test_kv_cache_append.cpp`

> 模型 `S:\NLP_Qwen\WaveCut-Ternary-Bonsai-2-27B-NInfer-v3\Ternary-Bonsai-2-27B-ninfer-v3.ninfer`；ids：`D:\ninfer-hip-migrate\ids_100000.txt` / `ids_32768.txt`；probe 基准在 `milestones\20260928_decode26_prefill431\probe\`