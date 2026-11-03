# 交接文档 — 2026-11-03 夜（性能攻坚 / 构建地基）

接手人请先读这一页，再读 OPTIMIZATION-LOG.md（每条实验都有 假设→改动→数字→判定→回滚点）。

## 0. 一句话现状
生产件 **没有被破坏**：`D:\ninfer-hip-migrate\build\old6.exe`（193,540,096 B，sha256 `A563ED6F…EAD8B`）就是已发布的 **pre-r6** 二进制，性能 **8K 35.72 / 96K decode 25.33 / 128K decode 22.38**。
目前**没有任何一份"从当前源码全量重编"的 exe 能到这个数**，最好的是 **33.6 / 24.2 / 77.9**（MTP）。差距 = 1.9 ms/step。

## 1. 今天最重要的发现：D 盘满，制造了整天的假故障
- 现象：`llvm-ar: truncated or malformed archive`、`clang: error: linker command failed due to signal`、链接失败后 **exe 被删除**（`probe_rebuilt\link_exe.py` 的行为）、多份候选 exe 一起消失。
- 真因：`LLVM ERROR: IO failure on output stream: no space on device`（当时 D 盘只剩 **170 MB** / 268 GB）。
- 已清理并释放到 **21.9 GB**：删了 `bench_bins\`（10.3 GB 可再生的微基准权重 .bin）、`build_nordc` 里 4 个旧 lib 副本（g5 / pre_gguf.bak / pre_rcs.bak / bak，约 1.3 GB）、`build\_gz\`（存档 obj 抽包）、`build\` 下除 old6/infer_mini_nordc 之外的所有 .exe 变体。
- **作废的错误结论**：不要再相信"archive 不能反复 llvm-ar r，会损坏"——那是磁盘写不进去。
- **保留的铁律**：链接会删 exe ⇒ 每次链接前先 `copy build\infer_mini_nordc.exe build\<tag>.exe`；`bench_bins` 若要用需重新生成。

## 2. 交班时正在跑的东西（唯一一个，跑完即止）
- 后台 job：`build\_fr2.bat` = `probe_rebuilt\full_rebuild.py`（440 TU，4 并行）→ `build\_mklib3.py` 装库 → `link_exe.py` → `build\BASE2.exe` → gate 三格，日志 `build\_fr2.log` / `build\_mk3d.log` / `build\_base2.out`。
- 进度：交班时 **323/440** obj 已重编（约剩 5-8 分钟）。**不要中断它**：一旦 `build_nordc\infer_hip.lib` 处于半成品状态，链接会失败并删 exe（这次已还原过一次）。
- 预期结果：`BASE2.exe` = 当前源码全量同源构建，应当回到 **8K ≈33.6 / 96K ≈24.2 / MTP ≈77.9**。若明显低于此，先查 `build\_mk3d.log` 里的 `lib bytes` 与未定义符号，再用 `build\_mklib3.py` 重装库。

## 3. 源码树与产物的真实路径（踩过坑）
- 源码：`D:\ninfer-hip-migrate\ninfer\src\...`（子目录名是 **ninfer**，写成 `infer\src` 是别名，能读不能 edit）。
- 模型：`E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer`（带 n；写 `E:\infer-models` 报 `open: No error`）。
- 引擎不能直接跑：必须 `python probe_rebuilt\run_capture.py build\infer_mini_nordc.exe <artifact> <args>`。
- 门禁：`python build\_gate.py --arms 8k,96k,mtp[,128k]`（基线在 `build\_gate_baseline.json`；arg 是**逗号列表**，不是空格）。
- 单 TU 重建：`build\_rebuild_g.bat <相对 src 路径>`（taskkill→compile_one→swap_lib→link）；全量用 `probe_rebuilt\full_rebuild.py` + `build\_mklib3.py`。
- 重编 GEMV 那批 TU 必须 `NINFER_EXTRA_DEFS=-DNINFER_VEC_DEBUG_OFF`，否则 `undefined symbol g_vec_rdbg`。
- 跑测纪律：GPU 串行；扫测进行中禁止编译/链接（会 taskkill 测试进程）；别对卡在 GPU 上的引擎进程 `Stop-Process`（曾导致整机死机）。
- 后台跑测一律 `tools.pwsh(run_in_background)` + `cmd /c "bat > log 2>&1"`，日志用 python 以 utf-8 读（PowerShell `>` 出 UTF-16LE）。

## 4. 性能账本（要打的仗）

### 4.1 目标与现状
| 指标 | old6（目标）| 当前源码最优 |
|---|---|---|
| 8K decode | **35.72** | 33.6 |
| 96K decode (fw96k@ctx131072) | **25.33** | 24.17 |
| 128K decode (true128k) | **22.38** | 22.11 |
| 96K prefill | **424.8** | 376.6 |
| 128K prefill | **363.6** | 317.5 |
| MTP dw2 (t3kL) | **78.50** | 77.93 |

### 4.2 8K 每步 1.9 ms 的归属（实测消融，H10 基座）
- MLP **15.6 ms @ 477 GB/s**（8.28 GB 权重）；GDN 投影 4.9 ms @ ~420 GB/s；attention ≈1 ms；attention 投影 ≈2.3 ms。
- 物理下限 11.75 GB / 640 GB/s = 18.4 ms（54.4 t/s）。
- i-quant 同卡同形状 **cols=1 可达 575 GB/s** ⇒ 只把 MLP 提上去就省 1.2 ms（+1.5 t/s），GDN 提到 480 再省 0.5 ms（+0.7 t/s）。

### 4.3 已彻底排除（别再重复）
- IQ3_S 反量化 ALU：抹掉只值 **+1.0%**（宏 `NINFER_IQ3_NOALU`）。
- IQ3_S load 条数：q0/q1 合并成一次 8 字节 load ⇒ **中性偏负**（32.25 vs 32.48；宏 `NINFER_Q8B`，默认关，改动在 `ggml_bridge_vec.cuh` 的 `Decoder<GGML_TYPE_IQ3_S>::decode`，备份 `.bak_q8b_20261103`）。
- 调参空间已封顶：非 fused 4 行 / fused 2 行 / 8 warp / unroll 2 是峰值；行流 8（-6.4%）、kVecWarps=16（-2%）、slice unroll 4（-1.5%）、fused 行流 4（中性）、T==2 两行（中性）、GDN dv2（中性）全部实测否掉。
- mmq 张量核：`has_matrix_kernel()` 对 IQ3_S 打开后 **零收益**（75.21→75.05）——T≤8 走的是 vec GEMV，根本不进矩阵核。
- 长上下文 13% prefill 缺口的二分：把存档 obj 换回 `prompt.cu`(317.7)、`ggml_bridge.cu`(318.9)、`causal_softmax_attention.cpp`(317.5)、`program_prefill.cpp`(317.6) **四刀全平**（基准 317.5）⇒ 不在这些 TU；纯存档库 H10 也只有 96K 378 / 128K 319 ⇒ **老 obj 救不回来**。

### 4.4 下一步唯一的正路（别人接手请从这里开始）
把 GEMV 的权重读改成 **warp 级协作装载**：现在是 8 个 lane 各自用 5-6 条零散 load 读同一个 110 字节块的片段；改成一组 lane 一次 128B 连续读进 smem/寄存器，再用 `__shfl` 把 q0/q1/qh/sg/sc 分发到对应 lane，然后走现有 `Decoder<>::decode`。这是 i-quant 那个 575 GB/s 的形状。改完后 `kernel()`（`ggml_bridge_vec.cuh:552`）的 `slice` lambda 是唯一调用点（`:617` 的 `D::decode(...)`），风险可控。
次优路：GDN 投影 420→480 GB/s（同样是 GEMV，IQ4_XS 已把查表搬进 smem，见 `kIq4TableWords`）。

## 5. 文件与工具清单
- 交接/日志：`OPTIMIZATION-LOG.md`（实验全记录）、`HANDOFF_20261103_objmap.md`（obj 代次考古）、`HANDOFF_20261103_build.md`（构建事故）、本文。
- 快照：`releases\ninfer-hip-0.1.0-pre-r6\`（= old6，已发布）、`releases\infer-hip-0.1.0-pre-r1..r5`。
- 冻结基座：`archive\base-H10\{H10.exe,ninfer_hip.lib}`。
- 关键常量：`kVecWarps=8`、`vec_rows<T,Fused>() = Fused ? 2 : (T>1 ? (T==2?2:1) : 4)`、`vec_step = Fused ? 1 : (T>1 ? (T==2?2:1) : 4)`、`kMaxVectorColumns=8`（`ggml_bridge.h:58`，含 `NINFER_MAXVEC1` 试验开关，默认 8）。
- 回滚点（`.bak_*`）散布在源码同目录，`ggml_bridge_vec.cuh` 有 `.bak_iq3alu_20261103`、`.bak_u32a2_20261103`、`.bak_sliceu4_20261103`、`.bak_rows8_20261103`、`.bak_fused4_20261103`、`.bak_t2rows_20261103`、`.bak_mtrows_20261103`、`.bak_w8_20261103`、`.bak_q8b_20261103`。

## 6. 用户红线（不要越）
- 只认 **≥35.72**（old6）的性能，33.6 不算成果，不要拿它当"基线"汇报。
- 不接受"源码丢了"作为结论；要求可复现的源码 + 同性能或更好。
- 不要问"要不要继续"，直接做；汇报只给数字和结论。
- GitHub 发布需用户单独授权（pre-r6 之后未再发布）。
