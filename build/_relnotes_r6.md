## NInfer-HIP 0.1.0-pre-r6 — prefill 又快了一档（8K~126K 全线 +10~15%）

本版只改 **harness 的 prefill chunk 默认值**，内核与数值路径一行未动（decode 全程持平 ±0.5%）。
可用的变快手段在本移植上基本被榨干了：chunk 2048 是最后一次纯调度收益。

### 改了什么
- prefill chunk **按 `--ctx` 自动分档**：`--ctx <= 65536 -> 2048`，`--ctx > 65536 -> 1024`。
  2048 把每 chunk 的权重读取次数减半、把 attention 的 K/V tile 复用拉长；但它把 workspace 从 240 MB 抬到 462 MB，
  所以超过 65536 时退回 1024（那段已贴近驻留预算，多提交 221 MB 会把 69K~98K 的掉速悬崖往下推）。
- 手动覆盖仍是 `NINFER_PREFILL_CHUNK=N`（必须是 128 的倍数）。

### 实测（RX 9070 XT 16GB，int4 KV `--kv rk4v4-e8`，graph on）
| prompt | `--ctx` | prefill | decode |
|---|---|---|---|
| 5,850 | 16384 | **947.6** (+10.0%) | 35.7 |
| 31,483 | 32768 | **743.1** (+12.1%) | 32.4 |
| 48,378 | 49152 | **632.8** (+13.9%) | 30.2 |
| 65,135 | 65536 | **549.5** (+14.7%) | 28.6 |
| 98,155 | 98304 | **422.2** | 25.3 |
| 126,306 | 131072 | **361.6** | 23.1 |

正确性 6 臂全过：`7F3K9Q` ×3、65K/96K 数字列表、**126K needle `K8M2Q9` ✅**。

### 这版查清的一件事：MTP 为什么卡在 ~52 t/s
给 multi-token verify 加了打点（`NINFER_MTTIME=1`），量出来 **verify 的 attention 几乎不随宽度涨**
（宽 3 → 0.5255 ms/层，宽 4 → 0.5736 ms/层，16 层共 8.4 / 9.2 ms）。
每多一列真正贵的是**投影**：T>1 时走 gguf 的向量内核（cols=1 能跑 575 GB/s，cols=4 只有 269 GB/s），
而张量核矩阵路径（mmq）在本移植上因 tile-layout 不匹配被全局禁用。
所以 `--draft-tokens 2` 仍是唯一划算档位（12K 上 AR 34.3 → 52.1，1.52×；3 档 49.7 反而倒退）。

### 怎么用
1. 下载下面的 `ninfer_mini_nordc.exe` 和 `chat.bat`（第二个附件），放进同一个文件夹；
2. 双击 `chat.bat`，第一次问模型路径（把 `.ninfer` 拖进窗口回车，会记住）；
3. 选 `[1] daily chat` 开始打字。

模型 artifact：`WaveCut/Qwen3.8-27B-GSQ-RCO-IQ3_S-NInfer-v3`（15,017,456,896 B，含 text + vision + mtp + dflash2）。

### 引擎
```
size   : 193,540,096 B
sha256 : A563ED6FF9A87F5AD672A9B0D57F28819CAE6E0F2A190B074FC0A0E15F5EAD8B
```

### 仍然不可用
多模态图像输入（引擎有通路、harness 无入口）· int8 KV（非确定性）· fp8 KV（QK 是未移植的 trap 桩）·
dflash2（坏路径）· 256K（容量不够，需 KV offload）· 并发 >1 · **prefill ≥64K 仍落后 llama.cpp**
（65K 550 vs 752 = 0.73×，126K 362 vs 575 = 0.63×）—— decode 侧则是我们领先（4K 1.4×、64K 2.5×）。

### 三条硬规则（务必遵守）
1. `--ctx` = prompt + max_new，一个 token 都别多开（多开一段就可能跌进驻留悬崖，126K 从 23 掉到 10）；
2. `--draft-tokens 2` 是唯一划算档位；真实上下文 ≥100K 请关 MTP；
3. 绝不对卡在 GPU 上的引擎进程 `Stop-Process`（会让 GPU 队列卡死，只能等或重启机器）。

完整能力表、证据链与未修项：仓库 `README.md` / `docs/VALIDATION.md` / `docs/PERF-CAPACITY.md` / `docs/CHANGELOG.md`。
