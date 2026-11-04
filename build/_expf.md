## exp-F：1K 每轮精确归因（NINFER_STEP_T）+ warp 几何扫描（2026-11-04）
### 方法（关键工具改进）
- `NINFER_STEP_T=1` 让 `decode.cpp:395-406` 每轮打印 `[step-t] ... ms=%.3f`（该窗口 = decode.cpp:333 `start` → :394，**包含** :390 `device.synchronize()`，所以是完整的单轮墙钟）。
- 驱动方式：直接跑 exe（cwd=build，PATH 需含 `C:\Program Files\AMD\ROCm\7.2\bin`，否则 rc=0xC0000135 STATUS_DLL_NOT_FOUND；Windows 下相对 exe 名不按子进程 cwd 解析，必须给绝对路径）。
- 指标：tasks_long.txt，--ctx 16384 --max-new 60 → 59 轮，取 **中位数 ms**（噪声 ±0.05 ms，比自报 t/s 精确一个量级）。
### 归因表（1K，中位数 ms/轮）
| 变体 | old6 | 当前 | 差 |
|---|---|---|---|
| full | 27.04 | 28.78 | +1.74 |
| skipMLP | 10.94 | 12.19 | +1.25 |
| skipATTN | 26.99 | 28.78 | +1.79 |
| skipGDNPROJ | 22.98 | 24.61 | +1.63 |
| skipMIXER | 17.36 | 18.56 | +1.20 |
| skipGEMV | 27.01 | 28.85 | +0.07 |
派生：**MLP 16.10 vs 16.59（+0.49）**、GDN 投影 4.06 vs 4.17（+0.11）、mixer 9.68 vs 10.22（+0.54）、attention ≈0、**其余（lm_head+norm+采样+脚手架）1.26 vs 1.97（+0.71）**。
⇒ 1.74 ms 缺口 = MLP 0.49 + mixer 0.54 + 其余 0.71。最大单项是"其余"，且 MLP 绝对成本 16.1 ms（8.28 GB → 514 GB/s，峰值 575）才是最大优化空间。
### warp 几何扫描（否证）
`-DNINFER_VEC_WARPS=n`（该宏在 `ggml_bridge_vec.cuh:33-37` 已有），1K 中位数：
8→28.80、4→28.85、6→29.28、10→29.01、12→28.89、16→29.15。**8 已是最优，几何饱和**，不要再扫 warp 数。
### 脚本
`build\_attr1k.py`（两 exe × 6 变体归因）、`build\_warpsweep.py`（warp 扫描）、`build\_stept.py`（单跑）。结果 JSON：`build\_attr1k.json` / `build\_warpsweep.json`。
