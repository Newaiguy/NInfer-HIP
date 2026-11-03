# 🚀 交接文档 B27：MTP / DFlash2 接线与测速任务书（2026-10-10）

> **本会话任务**：冻结 attention 内核优化（当前 28.4 基线可用），**跑通 MTP 和 DFlash2 投机解码，测 @32k 加成速度**，然后按用户指令发布 GitHub。上一份：`HANDOFF_B26_ATTN_STAGING.md`（28.4 基线）+ `HANDOFF_B25_FINAL.md`（总纲）。

## 一、当前状态（全部实测，构建链不变）

| 项 | 值 |
|---|---|
| **int8 @32k graph decode** | **27.7-28.4 t/s**（多次实测，cap75/55 逐字正确）|
| 当前 exe | `D:\ninfer-hip-migrate\build\ninfer_mini_nordc.exe`（16:39 构建）|
| 干净回滚点 | `backup_b265\infer_mini_nordc_night.exe` + `decode_t1_wmma_kvscale_28_4.cuh` |
| 默认构建 | `compile_one.py` 已带 `-DNINFER_HW_WMMMA -DNINFER_K_TILE`，**默认跑 graph（不加 --no-graph）** |
| 模型 | `E:\ninfer-models\Ternary-Bonsai-2-27B-ninfer-v3.ninfer` |
| ids | `D:\ninfer-hip-migrate\ids_*.txt`；cap 任务 `milestones\20260928_decode26_prefill431\probe\tasks_capdiag.txt`（**ctx 512**）|

**b26 遗留未解**：attention staging clock64 实测 ~14ms/步（理论 0.05ms，500x 异常），128B 满宽修复崩了（5.7 t/s）已回滚 → 留待内核主线重启时攻。**本次不做内核**。

## 二、MTP / DFlash2 现状（源码已查）

### CLI（mini_main.cpp 已支持）
```
--spec mtp|dflash|dflash2
--draft-tokens N
--lm-head-draft
```
- `--spec mtp` → `SpeculativeBackend::Mtp`
- `--spec dflash` → `DFlash`
- `--spec dflash2` → `DFlash2`
- 引擎侧实现文件（已确认存在且完整）：
  - MTP 主循环：`ninfer/src/models/qwen3_5/program/speculative/mtp.cpp`（21KB，含 round/verify/accept/AR 全流程 + NINFER_PROFILE_DECODE 计时 + TEMP DEBUG dump）
  - DFlash2：`ops/attn_input_proj/q8/q8_dflash2_attn_input.cu`、`ops/linear_swiglu/q8/q8_dflash2_linear_swiglu.cu`、`models/qwen3_5/load/dflash2.cpp`
  - MTP 内核：`ops/kernel/mtp_round.cuh`、`ops/launcher/mtp_round.{cu,h}`
- **历史状态（HANDOFF_MASTER §七.8）**："MTP round 机制坏（v1.1），接受率 3/3 但极慢 3.47@100k"；"DFlash2（q4 shape 缺）"。这些是**旧结论，需重测**（当前 exe 是新构建，未验证过投机路径）。

### 可能的问题点（先验证再改）
1. **构建链接**：mini_main 编译时是否把 mtp/dflash2 的 obj 链进 lib 了？如果没链，`--spec` 会链接失败或运行时找不到符号。**第一步先确认**
2. **MTP round 计时**：B 系列说 round 机制坏（接受率 3/3 但慢）——可能是 AR 步（自回归草稿）开销大于收益，或 graph 捕获与投机冲突
3. **DFlash2 q4 shape 缺**：旧结论说 DFlash2 需要 q4 权重 shape 当前没有——需确认 t2 权重能否驱动 DFlash2
4. **graph 模式与投机**：投机涉及多步 kernel，graph 捕获可能不兼容 with draft 循环——如果 graph 崩，用 --no-graph 测投机（但要记 no-graph 基线 23.3）

## 三、任务书（按顺序）

### 第一步：确认当前 exe 的 MTP 链接状态
```bash
# 链接是否包含 mtp/dflash2 符号
python -c "check exe imports"  或直接跑 --spec mtp 看是否报错
ninfer_mini_nordc.exe <model> --ctx 34000 --kv int8 --ids ids_32768.txt --max-new 20 --spec mtp --draft-tokens 4 --no-graph
```
- 若报"找不到符号/无法定位"→ 需要把 `models/qwen3_5/program/speculative/mtp.cpp` 等 obj 加进 ninfer_hip.lib 再链接（swap_lib.py 逐个换）
- 若跑起来但很慢/崩 → 走第二步

### 第二步：核对 mini_main 是否正确转发 --spec
看 mini_main.cpp L148-162（已确认解析存在），确认 options.speculative.backend 被引擎正确消费。

### 第三步：跑通 MTP 并测速
用 **no-graph**（投机+graph 冲突风险）跑 @32k：
```bash
ninfer_mini_nordc.exe <model> --ctx 34000 --kv int8 --ids ids_32768.txt --max-new 40 --spec mtp --draft-tokens 4 --no-graph
# 或 graph 版先试（不加 --no-graph），崩则回退 no-graph
```
- 记录：decode t/s（有投机 vs 无投机 28.4/23.3）、cap 正确性、`[mtp-timing]` / `[mtp-draft]` 输出的接受率
- 预期：MTP 若接受率高，decode 应显著 >28.4；若 AR 步贵，可能反而慢（旧结论 3.47@100k）

### 第四步：DFlash2
```bash
ninfer_mini_nordc.exe <model> --ctx 34000 --kv int8 --ids ids_32768.txt --max-new 40 --spec dflash2 --draft-tokens 4 --no-graph
```
- 若 q4 shape 缺报错，查 `models/qwen3_5/load/dflash2.cpp` 需要什么 weight 形状，评估是否有 t2 等价路径

### 第五步：发布 GitHub（等用户最终确认）
- 需要：README（项目目的/构建/用法/性能数字）、.gitignore（排除 build/模型/探针 .exe/.o/备份）、清理敏感信息（ids、代理端口记忆、本地路径）
- 本次改动的源码变更清单（B24-B27）需写进 README 或 CHANGES

## 四、关键命令速查（复制即用）
```bash
# 构建
cd D:\ninfer-hip-migrate\probe_rebuilt && python compile_one.py <rel> && python swap_lib.py <rel> && set NINFER_NORDC=1& python link_exe.py
# 32k 测速（graph）
ninfer_mini_nordc.exe E:\ninfer-models\Ternary-Bonsai-2-27B-ninfer-v3.ninfer --ctx 34000 --kv int8 --ids D:\ninfer-hip-migrate\ids_32768.txt --max-new 20
# cap 验证（ctx 512）
ninfer_mini_nordc.exe E:\ninfer-models\Ternary-Bonsai-2-27B-ninfer-v3.ninfer --ctx 512 --kv int8 --max-new 16 --tasks D:\ninfer-hip-migrate\milestones\20260928_decode26_prefill431\probe\tasks_capdiag.txt
# 投机
+ --spec mtp|dflash2 --draft-tokens N （graph 崩则加 --no-graph）
```

## 五、纪律
- **所有改动前备份**到 `backup_b265\`（源码 + exe 成对）
- 每步 A/B 用 wall-clock + cap 逐字；投机路径 cap 要重新验证（量化边界同 int8）
- event-pair/ID 计时不可信，只看墙钟 + [mtp-timing]（QPC 计时是可信的）
- 发布前跑一次 28.4 基线回归确认没破坏

> 模型 E:\ninfer-models\...；ids D:\ninfer-hip-migrate\；探针 probe_rebuilt\；HANDOFF_B25（总纲）+ B26（staging）+ 本文件（MTP/DFlash2 任务书）= 完整决策链