# 🚚 硬盘故障迁移交接 README（2026-10-03）

> **背景**：G 盘（文档卷）出现磁盘故障，`G:\ninfer-hip\probe` 目录 `corrupted and unreadable`，
> 部分文件损坏。工作目录已紧急迁移到 D 盘。本文档是迁移交接的唯一权威记录。

## 一、已迁移内容（源 G 盘 → 目标 D 盘）

### D:\ninfer-hip-migrate（NInfer 移植项目主体）
| 目录 | 文件数 | 说明 | 状态 |
|---|---|---|---|
| `ninfer/` | 1758 | **引擎完整源码**（src/ 全部内核 + 头文件） | ✅ 1 文件损坏（见下） |
| `shensanshu/` | 1545 | **原版 NInfer 参考**（ambolio-base 等） | ✅ 完整 |
| `milestones/` | 731 | 历史快照（20260927 起全部里程碑） | ✅ 完整 |
| `shim/` | 16 | HIP/CUDA shim（编译依赖） | ✅ 完整 |
| `build/` | 947 | 编译产物（exe/lib，1.98GB） | ✅ 完整（可重建） |
| `build_nordc/` | 535 | .obj/.lib + _cc_*.bat 编译脚本 | ✅ 完整（可重建） |
| `rocwmma_include/` | 114 | rocWMMA 头 | ✅ 完整 |
| `ternary/` | 1 | 三元内核辅助 | ✅ |
| `dump/` | 33 | 调试转储 | ✅ |
| `eval_out/` | 3 | 评测输出 | ✅ |
| **`probe_rebuilt/`** | 3 | **交接文档重建**（TARGETS/RESUME/PLAN） | 🔶 从会话记忆重建 |

### D:\Qwen3-27B-Deploy-migrate（9070XT 部署/评测）
- 顶层脚本/结果/文档 135 个（.py/.md/.json/.pdf/.parquet 等，~2MB）
- `eval_results/`（评测报告，1 文件）
- `tools/`、`test/`、`dflash_debug/`、`logs/` 的部分小文件
- ⚠️ llama.cpp / prism-llama / llama-hip-official 为 **git 仓库（可重建，未迁移）**

## 二、❌ 丢失/损坏（需恢复或重建）

1. **`G:\ninfer-hip\probe` 目录全部损坏不可读**（核心损失）：
   - 探针源码：`simt_dot_probe.cu`、`decode_wmma_probe.cu`、`bench_decode_gemv.cu` 等
   - 任务文件：`task_cap55.txt`、`task_cap75b.txt`、`tasks_capdiag.txt`
   - 所有 `_simt*.out`、`gsq_*.json`、`_q4v*.out` 等实测数据
   - → **TARGETS.md / RESUME_20261003.md / PLAN_simt_decode.md 已重建**（含全部关键结论与参数扫描数据）
   - → 其余探针可按重建文档重写（核心算法/布局已在 PLAN 记录）
2. **`ninfer/src/ops/sparse_moe/decode/sparse_moe_decode_plan.cpp`**（1.6KB）损坏不可读
   - → 可从 milestones 快照恢复（若该文件在快照中存在），否则按 sparse_moe 其他 plan 文件重写
3. **llama.cpp 源码 2 文件 CRC 损坏**（磁盘物理坏道，2026-10-03 确认）：
   - `llama.cpp/ggml/src/ggml-et/et-kernels/src/block_ops.h`（44KB）
   - `llama.cpp/common/common.h`（51KB）
   - → **可恢复**：llama.cpp 的 `.git` 已完整迁移（1022 文件），换盘后 `git checkout` 即可从本地 git 历史还原这两个文件
4. **prism-llama 差 3 文件**：`.git` 元数据部分（HEAD/config/description 等，git 可重建）；prism-llama 主源码已 51321/51324

## 三、D 盘空间警告
- 迁移后 D 盘剩余 **仅 ~5GB**（原 17.7 → 迁移后 5.2）
- **不可再往 D 盘写大文件**（llama.cpp git 仓库、模型文件勿放 D 盘）
- 如需继续，请清理 D 盘或换更大的目标盘

## 四、换盘后恢复步骤
1. 新盘挂载后，把 `D:\ninfer-hip-migrate` 整体拷回新盘同构路径（或直接用 D:\ 路径改构建脚本）
2. 恢复缺失头文件（若 build 报错）：从 `milestones\*\ninfer\src\ops\linear\ternary\` 拷 `ternary_dispatch.h`（本次迁移前曾误删过一次，已用 milestone 版恢复）
3. 确认模型路径：`S:\NLP_Qwen\...`（换盘后核对 S 盘）与 `D:\ninfer-models\ternary_bonsai_27b_v3.ninfer`
4. 按 `probe_rebuilt\RESUME_20261003.md` 的构建链重编：`.cu → _cc_*.bat`、`.cpp → compile_one_cpp.py`、`swap_lib.py → link_exe.py`、`NINFER_NORDC=1`
5. 用 `NINFER_ATTN_SIMT=1` 启用 SIMT decode（@100k 24.51 t/s，bf16 最优）

## 五、关键路径索引（迁移后）
- 总纲：`D:\ninfer-hip-migrate\probe_rebuilt\TARGETS.md`
- 进度：`D:\ninfer-hip-migrate\probe_rebuilt\RESUME_20261003.md`
- SIMT 计划：`D:\ninfer-hip-migrate\probe_rebuilt\PLAN_simt_decode.md`
- 引擎源码：`D:\ninfer-hip-migrate\ninfer\src\`
- 原版参考：`D:\ninfer-hip-migrate\shensanshu\ambolio-base\`
- 编译脚本：`D:\ninfer-hip-migrate\build_nordc\`

## 六、当前技术状态一句话
**SIMT decode 已集成（@100k 24.51 t/s，wmma 15 的 +63%）；剩余最大优化头是 64 层 MLP/GDN 三元 GEMV（占 decode 43%），对齐探针可再 +15-20% → 逼近 30 生死线；MTP 修复（2.5-3×）是 v1.1 直接跨过 30 的杠杆。**