# HANDOFF B34：MTP cached WMMA 归零根因修复（2026-10-28）

> **今天最重要的一件事**：定位并修掉了让 MTP 接受率长期趴在 15-22% 的**致命 bug** —— `causal_softmax_attention_cached` 的 T=1 WMMA 变体对**任何 KV 格式**（bf16 / rk4v4-e8）都输出 `||a||=0.000`（partials 全是 `-inf` 哨兵 + NaN）。这条路径**只有 MTP 在用**（主模型 decode 走 append 变体），属于从未被验证过的死代码。切回 SIMT 后教师强制接受率 **22.2% → 33.3%**（+50% 相对），target-head 上界 45.8%。

---

## 一、代码改动（已编译 + link，exe 已更新）

**文件**：`D:/ninfer-hip-migrate/ninfer/src/ops/softmax_attention/dense/causal_cache/causal_softmax_attention.cpp`（`causal_softmax_attention_cached`）

给 WMMA 分支加门控，**默认关闭**：

```cpp
static const bool cached_wmma_on = [] {
    const char* e = std::getenv("NINFER_CACHED_WMMA");
    return e != nullptr && e[0] == '1';
}();
if (cached_wmma_on && q.ne[2] == 1 &&
    (cache.storage == KvCacheStorage::BFloat16 || ... RotatedInt4KeyInt4ValueE8 ...) &&
    detail::decode_t1_wmma_enabled()) {
```

⇒ cached 路由默认落到经过调优的 **SIMT small-T 内核**；`NINFER_CACHED_WMMA=1` 可回退做 A/B。

**唯一调用点**：`D:/ninfer-hip-migrate/ninfer/src/models/qwen3_5/execution/text.cpp:893`（`mtp_prefill_chunk` 的 prefill-final 列）。改这一个门控不影响主模型任何路径。

---

## 二、证据链（为什么确定是这条路径）

| 观测 | 数值 | 结论 |
|---|---|---|
| `[mtp-attn-dbg] ||a||` | **0.000**（修复前）→ **171.220 / 170.422 / 178.251**（修复后） | attention 分支此前对 logits 贡献恒为零 |
| 消融 `NINFER_MTP_SKIP_ATTN=1` | 接受率 21.1/21.9/15.6/24.2/21.9/30.5 ≈ **基线 22.2% 不变** | attention 完全没用上 |
| 消融 `NINFER_MTP_SKIP_MLP=1` | 3.9-11.7%（≈7%） | MLP 承担全部信号 |
| `[t1wmma-dbg2]` | `splits=64 acc(nonzero=276480 absum=nan) m(max=-3.4e+38 = -inf 哨兵) l(absum=nan)` | 每个 key 都被 mask 掉、累加器 NaN |
| **`--kv bf16` 复测** | `||a||` 依然 **0.000**（bf16 接受率 20.3/18.8/27.3/23.4/31.2%） | **不是 int4 的问题，是 WMMA 变体本身** |
| `NINFER_MTP_DIRECT_ATTN=1`（走 append 变体） | drafts 与 cached 完全相同 `35000 15836 40557` | 两条路径都给同一个（错的）答案 —— 因为当时 cached 输出 0，direct 也错，需重新 A/B |
| 排除项 | `q nonfinite=0 max=15.375`；`k_scale 0.42-0.55` 合理；`k_pages.ne=[128,64,4,129]`；`||kn||=1774 zeros=0`；`NINFER_KV_ZERO_INIT=0` 无变化 | KV 写入、量化 scale、Q 都健康 |

---

## 三、教师强制 oracle 基础设施（今天新加，`text.cpp`）

- `run_final_column(final_col, x_col, ah_col, hidden_out, logits_out, token_out)` —— 把原来 `if (final_chunk)` 的最终列逻辑提成 lambda（`x_col`/`ah_col` **按值**传 Tensor，因为 `ffn(...)` 会就地写）。
- 尾部 slab `x_tail`/`ah_tail` 在 bulk scope **之前**分配，stem 后 `cudaMemcpyAsync` 拷最后 `oracle_cols` 列，避免 `work_.reset()` 失效。
- **`NINFER_MTP_ORACLE_LOOP=n`**：对最后 n 列逐列做教师强制，打印 `[mtp-oracle-loop] draft col=%d embed=%d got=%d want=%d HIT|MISS` + 汇总接受率。判据：**draft 侧 `want = ids[col+1]`**（draft head 多消费一个 embedding）。
- **`NINFER_MTP_TARGET_ORACLE=1`**：用 target lm_head 跑同一列 → 给出"hidden 足够好时能到多少"的上界。
- `NINFER_MTP_ATTN_DBG=1`（`||a||`/`||gate||`/`||x||`，前 4 次）、`NINFER_MTP_KVDBG=1`（`||kn||`/`||v||`/`||ah||`）、`NINFER_MTP_SKIP_ATTN`/`SKIP_MLP` 消融、`NINFER_MTP_COL_BACK=n`（单列 oracle）。
- **踩坑**：删 `if (final_chunk) {` 时容易多留一个 `}`，编译器报 `text.cpp(959): error C2653: "TextContext" 不是类或命名空间名` —— 那是函数被提前闭合的标志。

---

## 四、实测数字汇总（int4 rk4v4-e8）

### 教师强制（short 语料 prompt=5642、ctx8192、max-new 4、dw4、--no-graph）
| 配置 | 接受率 |
|---|---|
| 修复前 baseline | 22.2%（341/1539） |
| 修复前 SKIP_ATTN | ≈22% |
| 修复前 SKIP_MLP | ≈7% |
| **修复后** | **44/128=34.4%、36=28.1%、31=24.2%、45=35.2%、40=31.2%、60=46.9% ⇒ 256/768 = 33.3%** |
| target-head 上界 | 45.8%（705/1539） |

### 真实投机循环 draft-width 扫描（tasks_long prompt=31483、ctx32768、max-new 24、graph on）
| dw | rounds | accepted 合计 | 每轮接受 | decode t/s |
|---|---|---|---|---|
| 1 | 20 | 3 | 0.150 | 25.23 |
| 2 | 20 | 3 | 0.150 | 19.96 |
| 3 | 20 | 3 | 0.150 | 16.03 |
| 4 | 20 | 3 | 0.150 | 13.28 |

- **关键**：接受数**完全不随 dw 增长**（dw1 与 dw4 都是 3/20）⇒ 第 1 个 draft 就 15% 命中，第 2 个起**链式归零**。
- 对照：纯 AR 32K decode **29.5 t/s** ⇒ **现在 MTP 是净亏损**（dw1 25.23 都追不上 AR）。每轮成本随 dw 线性增长（≈40ms/dw 单位），说明**每多一个 draft 就多付一次完整 head（全词表 248320×5120 bf16 ≈ 2.5GB 权重重读）+ 一次 MTP 层**。
- 前次 32K dw3 真实轮次样本：`accepted=1` 出现在 12 轮里的 3 轮，其余 `accepted=0`。

---

## 五、今天新发现的两条重要线索（明天从这里开始）

### 1. 语料是乱码，接受率被系统性压低（高优先级，成本极低）
`tasks_long.txt` 是 UTF-8 中文，但**引擎按 GBK 解码** ⇒ 模型看到的是 mojibake，下一 token 本来就更难猜。这会同时压低教师强制接受率和 target-head 上界（45.8% 对真实散文 argmax 明显偏低）。
- 已生成纯 ASCII 语料：**`D:/ninfer-hip-migrate/tasks_ascii.txt`**（由 `build/_mkascii.py` 从 `probe_rebuilt/ARCH_MASTER.md` + `ARCH_AMD_GFX12.md` + `README_MIGRATION.md` 抽英文正文，29,164 字符 / 3,737 词，已过滤以 `#` 开头的行，无 BOM）。
- **明天第一件事**：`NINFER_MTP_ORACLE_LOOP=128 NINFER_MTP_TARGET_ORACLE=1` 在 tasks_ascii.txt 上跑一次。
  - 若 target 上界升到 70%+ 且 draft 接受率显著上升 ⇒ 我们的 MTP 其实没那么烂，之前的悲观数字是语料假象，接受率问题要重新评估。
  - 若仍 33% 左右 ⇒ MTP hidden 流确实有系统性问题，继续查。

### 2. 每轮成本结构（性能侧，MTP 要变成净赚必须解决）
dw1 已经 25.23 < AR 29.5，说明**即使接受率提到 100%**，dw1 也需要至少 2 token/轮（≈×2）才能赢。当前每轮 ≈ 40ms（AR 单步 33.9ms），额外开销来自：
- 每个 draft 位置跑一次 **MTP 层 + 全词表 output_head**（`mtp_->output_head`，248320×5120 bf16 ≈ 2.5GB）；
- verify 是 width=4/5 的一次前向（权重读一次，但 lm_head 要算 4-5 列）。
- **可选杠杆**：`--lm-head-draft` 启用 `ProposalHead::Optimized`（proposal 组件里的 `gguf_q4_k` head ≈ 730MB + token_ids 重映射），能把每列 head 成本降到 ~1/3。**我们所有跑测脚本都没传这个参数**（`proposal_head_ == nullptr` ⇒ 走全词表 `mtp_->output_head`）。注意 B32 时代的记录说 `--lm-head-draft` 在 Bonsai 上仍 0 接受率，但那是三元模型时代，需要重测。

---

## 六、当前状态与如何复现

- **exe**：`D:/ninfer-hip-migrate/build/ninfer_mini_nordc.exe`（已含 cached→SIMT 修复）
- **模型**：`E:/ninfer-models/Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer`
- **构建链**：`python probe_rebuilt/compile_one.py '<相对 ninfer/src 路径>'` → `python probe_rebuilt/swap_lib.py '<同路径>'` → `Get-Process ninfer_mini_nordc | Stop-Process -Force` → `$env:NINFER_NORDC="1"; python probe_rebuilt/link_exe.py`（.cu/.cpp 通用；`ops/linear/gguf/*.cpp` 用 `compile_cpp_hip.py`）。编译 2-7 分钟，必须后台跑。
- **跑测脚本**（都写 .bat 用 `cmd /c` 调，避免 PowerShell 编码问题）：
  - `build/_run_simtcached.bat` → `build/_simtcached.txt`（oracle loop + attn dbg）
  - `build/_run_mtp_speed.bat` → `build/_sp_short.txt` / `build/_sp_32k.txt`
  - `build/_run_dwsweep.bat` → `build/_dw1..4.txt`
- **读日志**：`$env:PYTHONIOENCODING="utf-8"; python -c "..."` 以 utf-8 打开，**绝不用 PowerShell `| Out-File`/`*>`**（默认 UTF-16LE）。

---

## 七、明天的优先级

1. **ASCII 语料 oracle**（10 分钟）：判定接受率是不是语料假象。
2. **`--lm-head-draft` 重测**（20 分钟）：降低每列 head 成本，看能否让 MTP 变净赚。
3. **draft 链第 2 位归零**：第 1 位 15%、第 2 位 0%，说明喂回去的 token/hidden 有问题；配合 `NINFER_MTP_DIRECT_ATTN` 在**修复后**重新 A/B（今天那次 A/B 是在 cached 归零的前提下做的，结论作废）。
4. **可选**：修 `causal_decode_t1_wmma_cached_launch` 的 split 推导（`decode_t1_wmma.cuh:639` 的 `active_split_count`/`write_neutral`），修好后 MTP attention 可走 WMMA 提速；但 SIMT 目前每轮只多 0.1-0.3ms，优先级低于接受率。

## 八、与 GitHub 发布的关系（用户 m09815 定的门槛）
> "把 mtp 修好再发吧，kv mem 版应该也是用了 mtp。我们如果修到同接受率应该就超过 llama.cpp 了"

现状：kvmem 同语料 32K prefill 635.32 / decode 37.04；我们 32K prefill ~600（基本逼平）、decode 29.5（AR）。**MTP 修到 ≥50% 接受率就能反超 kvmem 的 37 t/s**。发布仍需用户单独授权。
---

# B34 续：MTP 真实收益验证 + 采集编码 bug 修复（2026-10-29）

## 1. 修掉了一个长期污染读数的工具 bug（重要）
`D:/ninfer-hip-migrate/probe_rebuilt/run_capture.py` 第 22 行原来是
`subprocess.run(..., capture_output=True, text=True, errors="replace")` —— `text=True` 用**系统 ANSI 代码页（cp936）**解码子进程的 **UTF-8** 字节，于是引擎写出的每个 UTF-8 中文字节都变成乱码、再被写回日志。

**后果**：所有中文 prompt 回显和输出在日志里都是 `鐢ㄦ埛鍗冲皢瀹屾垚` 这种双重编码形态，导致上一块得出「语料是 mojibake、模型看不懂中文」的**错误结论**。

**已修**：改为捕获原始 bytes 后显式 `decode("utf-8","replace")`（`vc_env()` 里的 `cmd /c` 调用也一并改）。
**验证**：`tasks_zh_small.txt`（合法 UTF-8）跑出来是通顺中文 `无法从该问题中合理推导出用户的使用意图`。
**结论更正**：语料没问题，模型看到的中文是正确的；之前中文语料上的接受率/质量读数需要重测。

## 2. 三项 oracle 的完整对照（ASCII 语料，prompt=12427，int4，--no-graph）
| oracle | 命中/总数 | 接受率 | 含义 |
|---|---|---|---|
| target head（target hidden + lm_head） | 1103/1664 | **66.3%** | 模型自身的可预测性上界 |
| draft head（MTP hidden + mtp output_head） | 525/1667 | **31.6%** | 我们的 MTP |
| **xhead（MTP hidden + target lm_head）** | 521/1667 | **31.3%** | **与 draft 一致 ⇒ output_head 权重无罪** |
| q6_k 走 dequant+GEMM（`NINFER_Q6K_DEQUANT=1`） | 525/1667 | 31.5% | **与 vec 路径逐位相同 ⇒ q6_k 向量内核无罪** |
| skip attention | 495/1667 | 29.7% | attention 净贡献仅 **+2.0pp** |
| packed-final 变体 | 495/1667 | 29.7% | 与 skip-attn 完全相同 ⇒ 该变体 attention 贡献 0 |

⇒ 损失集中在 **stem + MLP 这段变换**，不在 output head、不在 q6_k、attention 也不是主因。
（对照：乱码时代的旧读数 target 45.8% / draft 33.3%，ASCII 上 target 上界升到 66.3%，说明旧数字被"文字更难"压低了，但 draft/target 保留率仍只有 48%。）

## 3. 决定性好消息：MTP 真实投机解码**已经净赚**
`tasks_ascii.txt`（12K tokens，合法英文技术文档）、`--max-new 32`、graph on：

| 配置 | 轮数 | 每轮接受 | tokens/轮 | decode t/s | 相对 AR |
|---|---|---|---|---|---|
| AR 基线 | — | — | 1.00 | 32.60 | — |
| **MTP dw1** | 22 | **0.409** | 1.41 | **35.86** | **+10.0%** |
| MTP dw1 + `--lm-head-draft` | 22 | 0.409 | 1.41 | 36.37 | +11.6% |
| MTP dw2 | 21 | 0.476 | 1.48 | 30.62 | −6.1% |
| MTP dw3 + lm-head-draft | 20 | 0.550 | 1.55 | 26.92 | −17.4% |

- **接受率从昨天的 15% 提到 41%（dw1）/47.6%（dw2）/55%（dw3）**，差距来自 cached-WMMA 归零修复。
- `--lm-head-draft`（proposal q4_k head）只快 0.5 t/s 且接受率完全不变 ⇒ **每列 head 不是瓶颈**，成本在 MTP 层本身。
- dw≥2 变亏的原因：每多一个 draft 就要多付一次**完整 MTP 层**（stem 投影 + 全上下文 attention + MLP），≈9ms/列。

## 4. 长上下文把收益吃掉（关键技术问题）
受控对照（同一份纯 ASCII 文本，只改长度）：

| 上下文 | prompt | AR | dw1 | 增益 | 每轮开销 |
|---|---|---|---|---|---|
| 12K | 12427 | 32.60 | 35.86 | **+10.0%** | 8.6ms |
| 32K | 37047 | 27.54 | 27.99 | **+1.6%** | 14.1ms |

- **接受率没变**（都是 0.409）⇒ 长上下文不影响 MTP 准确度。
- 是**每轮固定开销随上下文线性增长**（8.6 → 14.1ms）把收益吃光。
- 开销来源：① verify 的 width=2 要比 AR 多一列 attention（attention 成本 ∝ 查询数 × 可见 key 数）；② **MTP 层自己做一次全上下文 attention**（我们没实现 upstream 的 `set_mtp_attention_window`，上游 decode 只让 MTP 看"一个 sink page + 最新窗口"，所以它的读不随上下文增长）。
- ⇒ **32K/128K 要让 MTP 净赚，必须先做 MTP 的窗口注意力**（这也是本轮最明确的下一步）。

## 5. 新建的语料资产
- `tasks_ascii.txt`：12K tokens 纯 ASCII 英文技术文本（由 `build/_mkascii.py` 从 probe_rebuilt 的 ARCH_*.md 抽取，已过滤 `#` 开头的行）。
- `tasks_ascii32k.txt`：80,000 字符 ≈ 37K tokens（`build/_mkascii32k.py`，汇总全部 ARCH/HANDOFF 文档后循环填充）。
- `tasks_zh_small.txt`：29-token 中文短 prompt，用于编码回归测试。
- **注意**：`--tasks` 路径不加 chat template，所以模型会"续写"而不是"回答"，测小 prompt 时别把续写当成能力问题。

## 6. 环境铁律补充（本块新增）
- **跑测日志里的中文乱码先怀疑 `run_capture.py` 的 cp936 解码**，不要怀疑语料。已修。
- `NINFER_Q6K_DEQUANT=1` 会让 verify 阶段 OOM（`error: text/layers/0 verify columns=5: bad allocation`），只适合短跑对照。
- `NINFER_MTP_DIRECT_ATTN=1` 目前会让 oracle 循环完全不执行（0/0 命中，且输出退化），该 debug 路径本身有 bug，暂不要用它做判据。
---

# B35：MTP 窗口注意力已落地（--mtp-attention-window）

## 1. 做了什么

对标 upstream 的 `--mtp-attention-window`：让 **MTP draft 的注意力只读「1 个 sink page + 最新窗口」**，这样它的读代价不再随上下文增长；target 的 verify 仍然读全量 KV，所以**接受/拒绝的判断依然由精确前向决定**，正确性不受影响。

### 新增文件
- `D:/ninfer-hip-migrate/ninfer/include/ninfer/ops/paged_kv_window.h` —— 公开声明。
- `D:/ninfer-hip-migrate/ninfer/src/ops/launcher/paged_kv_window.h` / `.cu` —— device kernel `paged_kv_window_rows_kernel`（一 block 一行）。
- `D:/ninfer-hip-migrate/ninfer/src/ops/wrapper/paged_kv_window.cpp` —— 带 shape 校验的 wrapper（当前 text.cpp 直连 detail 启动器，wrapper 保留备用）。

### kernel 语义（照搬 upstream，已验证等价）
```cuda
p0    = positions[b*width];              // 该行最新位置
first = (p0 > window_keys ? p0 - window_keys : 0) >> 6;   // 窗口起始页
shift = first > sink_pages ? first - sink_pages : 0;      // 从前端丢掉的页数
out_table[j] = table[j < sink_pages ? j : j + shift];     // sink 页保持原位，其余重映射
window_positions[c] = positions[c] >= delta ? positions[c] - delta : positions[c];  // delta = shift*64
```
关键点：**只改读视图**。K/V 的 append 仍走 cache 自己的绝对页表，所以写到页里的数据不变，只有读的页表收窄；位置整体左移 delta 后，因果掩码仍然对齐（窗口内索引 k' 对应的绝对位置 = delta + k'）。

### text.cpp 改动（4 处）
1. `mtp_forward_tail` 的 batch 分支：抽出 `kv_view`/`table_rows`，窗口开启时用 `windowed_mtp_view` 重算并替换。
2. 同一函数的单行分支（prefill chunk / final-column proposal 走这里）同样处理。
3. 新增自由函数 `windowed_mtp_view(WorkSpaceArena&, DeviceContext&, base, table_rows, positions, valid_columns, ...)`。
4. 窗口值来自环境变量 `NINFER_MTP_ATTN_WINDOW`（0/未设 = 行为完全不变）。

## 2. 踩到的坑（重要教训）

**第一次实现把 `mtp_attention_window_` 加成 `TextContext` 的成员，导致引擎挂死。**

原因：`models/qwen3_5/execution/text.h` 被 `program/program_impl.h` 与 `program/context.h` 传递包含，`prefill.cpp`、`decode.cpp`、`speculative/mtp.cpp`、`speculative/target_verification.cpp`、`execution/draft.cpp` 等**全部**看得到 `TextContext`。只重编 `text.cpp` 就 swap+link，这些旧 obj 里的 `sizeof(TextContext)` / 成员偏移全是旧的 ⇒ ABI 不一致 ⇒ 第一次 prefill chunk 就 hung（引擎 12 分钟只跑 4 token，CPU 只 4s，卡在 GPU 同步上）。

**铁律：往被 program_impl.h / context.h 传递包含的头文件里加成员，必须重编全部相关 TU，否则一定 ABI 崩。**
本项目的正确做法：**状态放 .cpp 里的 file-static**（本次即如此，`static const std::uint32_t keys = [] { ... NINFER_MTP_ATTN_WINDOW ... }()`），只重编一个 TU 就安全。

## 3. 实测结果

### 32K ASCII（tasks_ascii32k.txt，prompt=37047，int4，graph on，max-new 32）
| 配置 | 每轮接受 | decode t/s | 相对 AR |
|---|---|---|---|
| AR | — | 27.54 | — |
| dw1 无窗口 | 0.409 | 27.81 | +1.0% |
| **dw1 + 窗口 2048** | **0.409** | **28.41** | **+3.2%** |
| dw2 + 窗口 2048 | 0.409 | 22.30 | −19% |
| dw3 + 窗口 2048 | 0.409 | 17.83 | −35% |

### 12K ASCII（tasks_ascii.txt，prompt=12427，max-new 32）
| 配置 | decode t/s |
|---|---|
| AR | 32.60 |
| dw1 无窗口 | 35.86（+10.0%） |
| dw1 + 窗口 2048 | 36.05（+10.6%） |
| dw1 + 窗口 512 | 36.20（+11.0%） |

- **正确性**：窗口开/关的 `===IDS===` **逐 token 完全相同**（32K：`40 1144 310 4252 821 5313 471 279 1156 369 9859 728 310 3165 264 15352 4087 303 8323 13 6558 728 3778`）⇒ 窄窗口没有破坏 greedy 等价性。
- **dw2/dw3 的接受率被窗口拉回到 dw1 的水平（0.409）**：窗口截断了 MTP 自己的上下文，第 2、3 个 draft 就不准了。上游同样接受这个取舍 ⇒ **dw1 + 窗口是唯一最优配置**。

### MTP 层内部计时（NINFER_PROFILE_DECODE=1 + --no-graph，32K + 窗口 2048）
```
[mtp-layer] 16 calls: stem=3.5 tail=17.9 ms (per call 0.22 / 1.12)
[mtp-layer] 32 calls: stem=3.5 tail=17.7 ms (per call 0.22 / 1.11)
```
⇒ **一次 MTP 层 = 1.34ms**（stem 0.22 + tail 1.12）。历史上记录的 3.4-4.5ms 是**没有窗口**时的数字，窗口把 tail 从 ~3-4ms 压到 1.12ms。

## 4. 由此得到的结论：瓶颈不在 MTP 层

32K 下：AR 单步 36.3ms；dw1 一轮 49.6ms（31 tokens / 28.41 t/s / 22 轮）。
一轮 = verify(2 列) + 1 次 MTP 层(1.34ms) ⇒ **verify(2 列) ≈ 48ms，是 AR 单步的 1.33×**。

也就是说：**投机解码在长上下文被 verify 的多列代价吃掉**。宽 1→2 让 attention 的查询数翻倍，而权重只读一次省下的那点开销补不回来。

⇒ 下一步真正的杠杆是 **verify 的列批处理**：让 2-5 个 verify 列共享同一份 KV tile 读取（类似 prompt 内核 Br=16/64 的做法），把「多一列」的边际成本压到接近 0。做到之后 32K 的净增益会从 +3% 变成接近 +40%（1.409 tokens/round ÷ 1.0× round cost）。
