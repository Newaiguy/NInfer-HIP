# 🚀 交接文档 B26：attention K+V+scale 满宽 staging 突破（+4%，2026-10-09 深夜续）

> **本会话干了什么**：从 B25 重启入口继续，终于定位并修成了 attention 散读墙的一部分——**K+V+scale 连续 staging 进 smem，首个 attention 正收益 +4%**（27.33 → 28.42 t/s，cap 正确，已固化为默认）。上一份：`HANDOFF_B25_FINAL.md`（仍在，本文件是重启实录）。

## 一、一句话现状
**int8 @32k graph 28.0-28.4 t/s（+4% vs B25 27.33，两周起点 23.3 → +22%）**，cap75/55 逐字正确（偶发 finish=1 注记/截断 = int8 量化边界，B21 已知，非回归）。K tile staging（之前单独 -1.5%）补上 V tile + scale staging 后转正；swizzle 实测无稳定收益已回滚。**今晚可用版本已固化**（backup_b265\ninfer_mini_nordc_28_4_final.exe + 源码）。

## 二、attention 10.7ms 的最终定位（方法论：clock64 设备插桩，绕过所有宏实验陷阱）
B25 的宏实验（fake KV/fake WMMA/skip）全部得出"attention 与读无关"的错误结论——**根因是编译器 DCE**：fake 常量被优化掉，实际测的是"空骨架"。正确测量 = **device clock64 插桩**（值喂副作用写，防 DCE）：
- **每 kv_head 每层 ≈ 0.135ms，16 层 × 4 头 ≈ 8.4ms/步**
- 换算带宽：每头遍历 32768 keys 读 K+V int8 = 16MB ÷ 0.135ms ≈ **118 GB/s = 理论 615 的 19%**
- **散读（256B stride）确实是墙，只是之前宏实验被 DCE 污染看不出**

教训（写进 B25 §七补充）：**所有"删代码测速"的宏实验必须验证不被 DCE，clock64 插桩 + 副作用写出才是可靠的 device 侧测量**。骨架探针（0.21ms）证明"循环+softmax+写"便宜，"真实 KV 读"才是 8.4ms。

## 三、修复（K+V+scale full staging，已默认）
在 `decode_t1_wmma.cuh` KInt8 body 的 kb 循环开头，用 `NINFER_K_TILE` 宏（**默认 ON，compile_one.py 已加**）：
1. **K tile**：64 keys × 256B codes → smem [64][256]（16KB，Vt 前半），每线程 128B 满宽连续读（4x sector 修复）
2. **V tile**：同款 → smem [64][256]（16KB，Vt 后半）——**B24 K tile 单独失败就是漏了它**
3. **scale tile**：K/V G64 scale 各 512B → 复用未用的 q_s 静态 8KB；QK 的 ksf、PV 的 vsf 从 smem 读
4. QK/PV 的 K/V codes 从 smem 组装，消除全部 attention global 散读

**smem 账**：K 16K + V 16K = 32K 正好用满 Vt（ps 8K 保留不动）；scale 512B×2 用 q_s（KInt8 body 未用，安全——已 grep 确认）。swizzle 尝试已回滚（bank 冲突收益 > 正确性风险，待后续用真实测量再试）。

## 四、实测矩阵（graph @32k int8）
| 版本 | decode | cap |
|---|---|---|
| B25 基线（无 staging）| 27.33-27.55 | ✓ |
| K tile only（B24 遗留宏）| -1.5%（更慢）| — |
| **K+V tile** | **28.37** | ✓ |
| **K+V+scale** | **28.42 / 28.45 / 28.37 / 27.99** | cap75 ✓ cap55 ✓ |
| K+V+scale + swizzle | 29.08 / 28.44（波动，无稳定收益）| ✓ 但**已回滚** |
| **默认链（compile_one 带宏）** | **28.0-28.4** | **cap75/55 逐字 ✓（偶发 finish=1 为 int8 量化边界）** |

## 五、下一步（按剩余 attention 空间）
- attention 仍有 8.4ms，目前 staging 只吃到 +1.1ms（28.46-27.33）——**8.4ms 理论上可到 ~2.5ms，还有 ~6ms 空间**，场景未达
- 剩余优化：① bank conflict 真实测量后做 swizzle（不盲试）② staging 与 QK/PV 双缓冲重叠（现每次 __syncthreads 后串行）③ scale 读取已消但 block_table 查表还在 smem 外
- **⚠️ 新可靠性问题**：B25 的 skip_attn/skip_gemv/skip_qstage 诊断门控仍在 launch.cu（默认关，无副作用）；B26 恢复基线时确认了 `decode_t1_wmma.cuh` 里 NINFER_K_TILE/FAKE_KV/FAKE_WMMA/PROFILE 宏都在但默认关——**发布前应清理或用证件说明**

## 六、本会话新增文件
- `probe_attn_skeleton.cu`（骨架探针，0.21ms 证明循环结构便宜）
- 构建脚本：`build_kv_tile.py` / `build_kv_scale_tile.py` / `build_attn_profile.py` / `build_fake_kv.py`
- 诊断宏：`NINFER_ATTN_PROFILE`（clock64 插桩，读尾部打印）——**不可用（cudaStreamSynchronize 打断 graph 捕获导致崩溃，仅用于单次测量）**

> 模型 E:\ninfer-models\...；ids D:\ninfer-hip-migrate\；cap 验证 ctx 512；HANDOFF_MASTER + B21+B22+B23+B24+B25+本文件 = 完整决策链