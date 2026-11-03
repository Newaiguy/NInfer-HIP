# 🚀 交接文档：B1 完成 + LUT 优化待编译（2026-10-04 凌晨）

> **背景**：G 盘（故障盘）脱机后 pwsh 执行器 ENOENT，无法继续编译验证。本会话所有成果已保存于 D 盘，重启会话后按本文档继续。

## 一、一句话现状
**官方 WaveCut/Ternary-Bonsai-2-27B-NInfer-v3（t2_g128_fp16 三元）已在 AMD 9070XT 引擎完整跑通**：cap75/cap55 逐字正确、prefill 412 t/s、decode @1024=31.28 / @100k=20.23 t/s。**刚完成的 GEMV LUT 优化代码已写入但未编译验证**。

## 二、重启会话第一步（先验证 LUT 优化）

```powershell
# ① 编译（gemv.cuh 的 LUT 改动被 gemm.cu include）
cd D:\ninfer-hip-migrate
$env:PYTHONIOENCODING = "utf-8"
python probe_rebuilt\compile_one.py ops/linear/ternary/ternary_rowsplit_gemm.cu
python probe_rebuilt\swap_lib.py ops/linear/ternary/ternary_rowsplit_gemm.cu
$env:NINFER_NORDC = "1"
python probe_rebuilt\link_exe.py

# ② 验证正确性（必须仍逐字正确）
$cap = "D:\ninfer-hip-migrate\milestones\20260928_decode26_prefill431\probe\tasks_capdiag.txt"
$env:NINFER_DECODE_WMMA="1"; $env:NINFER_ATTN_SIMT="1"
& "D:\ninfer-hip-migrate\build\ninfer_mini_nordc.exe" "S:\NLP_Qwen\WaveCut-Ternary-Bonsai-2-27B-NInfer-v3\Ternary-Bonsai-2-27B-ninfer-v3.ninfer" --tasks $cap --max-new 8 --kv bf16 --no-graph
# 期望：cap75="The capital of France is Paris." cap55="The capital of France is **Paris**."

# ③ 测速（@1024 快速 + @100k 最终）
$ids = "D:\ninfer-hip-migrate\milestones\20260928_decode26_prefill431\probe\ids_1024.txt"
& "D:\ninfer-hip-migrate\build\ninfer_mini_nordc.exe" "S:\NLP_Qwen\..." "hello" --ctx 4096 --ids $ids --max-new 64 --kv bf16 --no-graph   # 期望 > 31.28
& "D:\ninfer-hip-migrate\build\ninfer_mini_nordc.exe" "S:\NLP_Qwen\..." "hello" --ctx 100500 --ids D:\ninfer-hip-migrate\ids_100000.txt --max-new 64 --kv bf16 --no-graph  # 期望 > 20.23
```
**LUT 改动内容**（gemv_smem kernel）：`ternary_rowsplit_gemv.cuh` 加了 `__shared__ float4 t2_lut[256]`（每 CTA 构建,T2/PQ2 按模板 `T2Codec` 选表）,decode 改为每 byte 一次查表得 4 权重。**若正确且提速 → 继续；若乱码 → 回滚**（备份在 `D:\ninfer-hip-migrate\build\backup_simt2_20261003_233317\` 附近,gemv 改动也可从 git/milestones 恢复）。

## 三、性能基准（同卡 9070XT,同模型 v3）
| 阶段 | @1024 decode | @100k decode | prefill |
|---|---|---|---|
| t2 初版接通 | 28.1 | 19.75 | 22 t/s |
| +MMA prefill | — | — | 412 t/s |
| +算术化解码 | 29.76 | — | — |
| +模板化 | 31.28 | 20.23 | 257 t/s |
| +LUT（未验证）| 期望 33+ | 期望 22+ | — |

## 四、已确认的关键事实（勿重复探索）
1. **v3 三元用 iamwavecut bit0/bit1 codec**（00→0,01→+1,10→0,11→-1）,算法式 = `(field&1)*(1-2*((field>>1)&1))`；**不是** llama.cpp 的 (c-1)
2. **@100k attention 是 DRAM 带宽受限**（每层 409.6MB / 1.5ms = 273 GB/s = 43% 利用率）：双 key 减 sync（-1.9%）、KV q4_0 量化（-8% 反量化开销）、splits 默认最优——**三个方向全被数据否定,别再试**
3. **GEMV 是 @100k 最大头**（29ms/49.4ms=59%）,T2 比 PQ2 慢 1.6×（228 vs 372 GB/s）纯解码指令拖累 → LUT 是对的方向
4. 架构：24 q heads / 4 kv heads（GQA 6:1）/ head_dim 256 / 64 层（16 full-attn + 48 GDN）

## 五、构建链（G 盘脱机后全部在 D 盘,已验证可用）
- `.cu` 编译：`python probe_rebuilt\compile_one.py <rel>.cu` → 产出 `build_nordc\<stem>.o`
- `.cpp` 编译：`python probe_rebuilt\compile_one.py <rel>.cpp` → 产出 `.obj`
- 换进 lib：`python probe_rebuilt\swap_lib.py <rel>`（必须先 swap 再 link,否则静默链旧对象）
- 链接：`$env:NINFER_NORDC="1"; python probe_rebuilt\link_exe.py` → `build\ninfer_mini_nordc.exe`
- 注意：`PYTHONIOENCODING=utf-8`（GBK print 崩）

## 六、改动文件全清单（B1 全程,D 盘 ninfer 树）
weight.h(+T2_G128_FP16=11)、formats.cpp、weight_view.cpp、prepare.cpp、weight_input.cpp、linear.cpp、linear_add.cpp、linear_swiglu.cpp、embedding.cpp、embed_gather.{cu,h}、gdn_input_proj.cpp、attn_input_proj.cpp、ternary_rotation.cpp、ternary_row_view.h、ternary_rowsplit_storage.cuh(+T2 atom)、ternary_rowsplit_gemv.cuh(+t2_field/LUT/t2_codec)、ternary_rowsplit_gemm.cu(mma_admits+launch_by_qtype)、ternary_rowsplit_mma_prefill.cuh(+t2_lut_value/WMMA2 LUT)、ternary_rowsplit_mma_small_t.cuh、model.{h,cpp}(+extra_device)、load.cpp(v3 signs 接线)
- 编译脚本：`D:\ninfer-hip-migrate\probe_rebuilt\{compile_one,swap_lib,link_exe}.py`

## 七、模型与数据文件
- 模型：`S:\NLP_Qwen\WaveCut-Ternary-Bonsai-2-27B-NInfer-v3\Ternary-Bonsai-2-27B-ninfer-v3.ninfer`（8.87GiB）
- 参考：`S:\NLP_Qwen\shensanshu-ninfer-kvmem`（沈三殊 34 补丁）`S:\NLP_Qwen\iamwavecut-ninfer-all`（上游源码）
- ids 文件：`D:\ninfer-hip-migrate\ids_100000.txt`、`ids_32768.txt`；milestones 有 ids_1024..4096
- 交接文档：`D:\ninfer-hip-migrate\probe_rebuilt\{README_MIGRATION,TARGETS,RESUME_20261003,PLAN_simt_decode}.md`

## 八、下一步（优先级）
1. **验证 LUT 优化**（第一节步骤）——成功则 @100k 有望 22+
2. **GEMV 继续压**：gemv_smem 的 LUT 若有效,推广到 tile/multi kernel；试 8 行/CTA sweep
3. **@100k 30 生死线的组合路径**：GEMV 对齐（29→20ms）+ MTP/DFlash2 投机（2.5-3×）——attention 带宽天花板 24ms 不动也够
4. **MTP/DFlash2**：v3 自带 MTP head(Q8)+DFlash2(Q4),`--spec mtp --draft-tokens 3` 可直接启用验证

> 若要回滚任何实验：`build\backup_*` 目录有分时备份（simt2_20261003_233317 等）。
