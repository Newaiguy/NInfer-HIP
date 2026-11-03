# HANDOFF 2026-10-29 — 量化 KV 长上下文垃圾：写入侧已证明逐字节确定，卡点在 T=1 decode 计算

目录：D:/ninfer-hip-migrate（引擎源码 D:/ninfer-hip-migrate/ninfer/src，产物 build/）
模型：E:/ninfer-models/Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer（15,017,456,896 B，含 text+vision+mtp+dflash2）
机器：RX 9070 XT 16GB / gfx1201 / Windows 11 26200 / HIP SDK 7.2.3

## 1. 今天的头号结论

**int4 / int8 KV 的长上下文随机垃圾不是写入问题，也不是 prefill 问题，是 T=1 decode 的计算在运行间漂移。**

### 证据 A（KV 存储逐字节相同）—— 决定性
新增 `NINFER_KV_DUMP_SEQ` 后，在 tasks_14000tok.txt（prompt=14346，ctx40960，--kv int8）上让 dump 落在第 15 次 append
（seq=14，此时池内已写入 14×1024=14336 个 token），同一条命令跑两次，7 个平面**全部 sha256 相同**：

| 平面 | 字节 | 结果 |
|---|---|---|
| kpages | 41,943,040 | 相同 5789faad8abecb5d |
| vpages | 41,943,040 | 相同 4b4015357e29f489 |
| kscale | 1,310,720 | 相同 3f759ab0c56ac094 |
| vscale | 1,310,720 | 相同 ef1bc903ea163ba0 |
| tables | 2,560 | 相同 4c5990157aa51194 |
| rows | 4 | 相同 |
| pos | 4,096 | 相同 |

而两次运行的**输出完全不同**：
- run A：`I'll start by thinking about the user's request. … Let me analyze what`（prefill 781.2 / decode 31.90）
- run B：三个反引号 + `大气 V. 1. ! IFE_BOOT`（prefill 778.7 / decode 32.15）

⇒ 同一份 KV 字节、同一份页表，一次干净一次垃圾 ⇒ 问题在读取/计算侧。这也解释了为什么 KV 池 zero-init、append 直接读页、E8 陪集编码器这些改动都没能解决它。

### 证据 B（prefill 层校验和一致）
同语料两次 `NINFER_DEBUG_LAYERS=1 NINFER_DUMP_MIN_T=1024 NINFER_DUMP_MAX=1000`，`build/_same.py` 判
**1000 行 `[dbg]` 全部逐字相同**（日志被截到 1024 行，只覆盖前约 1 个 chunk；真正意义上的全证是证据 A，因为 KV 池是整个 prefill 的产物）。

### 证据 C（两条 decode 内核都中招）
14346 int8 各 5 次：
- 默认 decode_t1_wmma：5 次首 6 token 都是合理英文但**每次不同**（`I'll start by investigating the` / `I'll start the conversation for` / `# 一、1)` / `I'll start the reply by` / `I'll start    cur_ad`），decode 31.7–32.2 t/s；
- `NINFER_DECODE_WMMA=0`（回落 small-T）：4/5 逐字相同 `# 最优路径:直接`、nw1 不同，decode **8.64–8.67 t/s（慢 3.7×）**。
⇒ 两个独立内核都漂移 ⇒ 共用环节（PagedKV 视图 / 索引 helper / 分裂覆盖），而不是某个内核的算术。bf16 走元素偏移、无 scale 平面 ⇒ 天然免疫。

### 证据 D（长度阈值模型作废）
同一 14346 语料 int8 graph-on 三次：垃圾 / 干净 / 前 9 token 干净后垃圾；ctx20480 垃圾、ctx81920 垃圾；
int4 + --no-graph 也垃圾；`NINFER_INT4_PROMPT_WMMA=0` 换成 ChunkedSmallT 同样垃圾；14346 bf16 干净。
⇒ 不是长度阈值、不是 CUDA graph、更不是我们自加的 int4 WMMA prompt 内核。

### 今天新排除的嫌疑（读代码后确认无问题，别再重复查）
- **采样不是随机的**：`milestones/20260928_decode26_prefill431/probe/mini_main.cpp:127 float temp = 0.0F;`（默认贪心），top_p=1.0、top_k=0、seed 只在给 --seed 时才设 ⇒ 输出漂移不可能来自采样。
- **argmax 的平局是确定的**：`ops/kernel/argmax.cuh:22-25 argmax_better` 规则是 `value > best || (value == best && index < best_index)`（同值取小 index）；
  `argmax_warp_reduce`/`argmax_block_reduce`（:27-55）与 `argmax_tiled_atomic_kernel`（:96-128）的 CAS 循环都用这条规则，给定 logits 结果唯一。
  （唯一待核的小尾巴：`int current = out[t];`(:120) 依赖 out 初值是合法 index，若初值是未初始化值会越界读 logits —— 明天顺手确认 `argmax_launch` 是否先填了初值。）
- **split 统计合并没有读未初始化槽**：`small_t.cuh:176 const float m = tid < splits ? partial_m[index] : -CUDART_INF_F;`、:186 同理 l=0，:192 只写 tid<splits 的 weights ⇒ 无未初始化读。
- **partial 与 reduce 的 active_split_count 公式一致**：`decode_t1_wmma.cuh:254-257` 用 `split_count_eff = gridDim.y*4` + `causal_small_t_active_splits<Geometry,false>`；
  reduce 侧 `decode_t1_wmma_launch.cu:300-307/:336-343` 是 `<Geometry,128,false,false,false,false>`（Int8=false）+ `launch_splits` ⇒ 只要 `launch_splits % 4 == 0`（实际 32）两侧相同。
- **witness 写 partial_acc 的代码是编译期开关**：`decode_t1_wmma.cuh:1056/:1060/:1357` 在 `#ifdef NINFER_DECODE_PV_MARK` 内，release 不定义。

## 2. 卡点（唯一、未解）

T=1 decode 路径在**输入完全确定**（KV 字节、页表、prefill 隐藏态都证明一致）的前提下，输出的 logits 在运行间漂移；
长上下文时漂移会把模型推进退化态（重复单 token：`Mar Mar`、`!!!`、`dig Dig dig`）。未定位到具体数值分歧点。

## 3. 明天从这里接着干（按顺序，全是一步可验）

1. **PDBG 逐值对拍 T=1 decode 首次调用**（最直接）：
   `NINFER_PDBG=1` + `--no-graph` 跑两次 14346 int8，比较 `build/_pq_*.bin`（partial_acc 统计）/ `build/_pza_*.bin`（acc 槽）/
   寄存器侧 dump（`decode_t1_wmma_launch.cu:192-291` 的 PDBG 段打印 vcode/kcode/vscale/kscale/table/posq 与 o 输出）。
   已有工具：`build/_chk_rep.py`（查 acc 32 周期重复）、`build/_cmp_wit.py`（两参数）、`build/_cmp_pd.py`。
   判据：输入全同而 acc 不同 ⇒ 分歧在 partial 内核内部；连输入都不同 ⇒ 分歧在视图/地址构造。
2. 若 PDBG 因 graph 不触发，就沿用今天的方法：把 `NINFER_DECODE_WMMA=0` 的 small-T 分支单独开 PDBG（该分支必然不进 graph）。
3. 顺手确认 `argmax_launch` 是否给 `out` 填了初值（见上）；这是唯一还没排除的"读未初始化"点。
4. 修好后立即落地 **rk8v4-e8**（K int8 G64 + V int4 G32，128K≈3.42GB < 运行时可用 5.16GB），这是 128K 的正解格式；
   decode 侧 `small_t_i8_launch.cuh:80-97` 的 `else if (packed_values)` 分支已经实例化 `<true, KvKeyCoding::Int8>`，几乎免费；
   prompt 侧要加 `KInt8Bf16`（已经写好，`NINFER_KINT8_BF16=1` 门控）与独立 `VInt4` 形参。

## 4. 今日代码/脚本变更

- `ninfer/src/ops/kv_cache/append/launch.cu:288-292`：dump 门 `if (seq < 1)` → `static const int kv_dump_wanted = []{getenv("NINFER_KV_DUMP_SEQ")…}(); if (seq == kv_dump_wanted)`（默认 0，保持旧行为）。
- 新增 `build/_rebuild_ap.bat`（单 TU：append/launch.cu → swap_lib → link，约 2 分钟）、`build/_cmpdump.py`（dump sha256 对拍）、
  `build/_same.py`（日志 `[dbg]` 行逐字对拍）、`build/_run_dump.bat`、`build/_run_pdet.bat`、`build/_run_rep.bat`。
- 保留产物：`build/_kvdA` `build/_kvdB`（各约 85MB dump）、日志 `build/_DA.txt` `_DB.txt` `_PA.txt` `_PB.txt` `_R_i8_g1..5.txt` `_R_i8_nw1..5.txt`。
- exe 现状：`build/ninfer_mini_nordc.exe` **194,662,400 B / 10-29 23:01:25** = 最新（含 KV_DUMP_SEQ）；
  `build/engineA.exe` 194,661,888 B / 22:22:30 = 上一版（KInt8Bf16，无 dump seq 改动）。跑对照务必确认用哪一个。

## 5. 环境/工具铁律（今天新增或再次踩到）

- dump 目录必须**先建**（fopen 失败是静默的）：`New-Item -ItemType Directory -Force build\\_kvdA,build\\_kvdB`。
- dump 在 append **开始时**同步抓 ⇒ seq=N 反映 N 次 append 之后的池状态；14346 语料共 15 次 append（末次 10 token）。
- `python build\\_showm.py <基名>`：只给 build/ 下的裸文件名；必须 `$env:PYTHONIOENCODING='utf-8'`。
- 读日志一律 `python probe_rebuilt/run_capture.py …` + `_showm.py`；**绝不用 PowerShell `| Out-File` / `*>`**（UTF-16LE 假象，会把通顺中文看成垃圾）。
- `[dbg]` 日志被截到 1024 行 ⇒ 全量逐层对照要分段跑或调 `NINFER_DUMP_MAX`。
- GPU 任务必须串行，先 kill 再起；本目录**不是 git 仓库**（不能 git diff 留档，改动靠本文件记录）。

## 6. 同一轮工作里已拿到、仍然有效的成果

- MTP 修好：12K 语料 dw1 decode **36.02 t/s vs AR 30.74（+17%）**，IDS 与 AR 逐 token 相同，接受率 55%；dw3 负收益、dflash2 仍坏（独立问题）。
- prefill 断崖修复（output-head scratch 只按 1 列预留 + QK 的 ki 循环改 `#pragma unroll 4` 消 VGPR spill 719→44 槽）：
  32K prefill **610–611 t/s**、128K prefill 174.8（此前 126 / 82.9）。
- int4（rk4v4-e8）128K 跑通：`--ctx 131072 --tasks tasks_128k.txt --kv rk4v4-e8`（prompt=127594）输出通顺中文，decode 18.9–29.6。
- MTP cached WMMA 恒 0 + SIMT softmax 两处 bug + attention 写回 shfl 覆盖 → 生成质量恢复（`216 slab 周期重复 = 0/216`，PDBG A/B 的 m/l/acc 全 0）。
- 配置现状：性能首选 `--kv rk4v4-e8`（容量最省，但 ≥14K 有随机垃圾风险）；最稳 `--kv bf16`（只到 ~32K，prefill 慢）。

## 7. 复现命令（照抄）

```
cd D:/ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
set ART=E:/ninfer-models/Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer

rem 1) 两次 dump 对照（seq=14）；目录要先建
set NINFER_KV_DUMP=D:/ninfer-hip-migrate/build/_kvdA
set NINFER_KV_DUMP_SEQ=14
python probe_rebuilt/run_capture.py build/ninfer_mini_nordc.exe %ART% --tasks tasks_14000tok.txt --ctx 40960 --max-new 16 --kv int8 > build/_DA.txt 2>&1
rem 换 NINFER_KV_DUMP 到 _kvdB 再跑一次 → build/_DB.txt
python build/_cmpdump.py build/_kvdA build/_kvdB
python build/_showm.py _DA.txt _DB.txt

rem 2) prefill 层校验和对拍
cmd /c build/_run_pdet.bat
python build/_same.py build/_PA.txt build/_PB.txt

rem 3) decode 路径重复性统计（默认 vs NINFER_DECODE_WMMA=0）
cmd /c build/_run_rep.bat

rem 4) 改完源码单 TU 重编
cmd /c build/_rebuild.bat            rem decode_t1_wmma_launch.cu
cmd /c build/_rebuild_ap.bat         rem kv_cache/append/launch.cu
cmd /c build/_rebuild_p.cu.bat       rem softmax_attention prompt.cu
```
