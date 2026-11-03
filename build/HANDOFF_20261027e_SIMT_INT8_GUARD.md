# HANDOFF 2026-10-27e — KInt8/SIMT 正确性回退修复 + 32K 消融归因（goal round 3）

## 1. 重大发现：SIMT 默认化把 int8 KV 静默跑成 bf16（已修）

### 事实链
- `decode_t1_wmma_launch.cu` 的 SIMT 分支（`:90-111`）实例化
  `causal_decode_t1_simt_partial_kernel<CausalD256H24Kv4, CacheInput, KFp16, KQ4, KFp8, KInt4E8, kGroupRows>`
  —— **第 6 个模板参数位是 KInt4E8，KInt8 被丢弃**。
- `decode_t1_simt.cuh:61-62` 模板签名只有 `<Geometry, CacheInput, KFp16, KQ4, KFp8, KInt4E8, QRows>`，
  分支链只有 KQ4 / KFp8 / KInt4E8 / KFp16 / else(bf16)。**没有 int8 解码器**。
- 因此 `if (simt_on ...)` 对 `KvCacheStorage::Int8Group64` 会落到 else 分支，
  把 int8 code plane 当 bf16 读 → KV 全错。

### 实测证据（ctx 8192, tasks_short.txt, prompt=5642, gen≈40, temp=0）
- int8 + WMMA（正确路径）: `40 5125 1017 579 1010 20684 303 279 9640 ...`
- int8 + SIMT（我上一轮默认开的路径）: `40 3172 4434 279 6157 321 31626 7123 ...`
→ 只共享第 1 个 token，第 2 个起全分叉。文本仍然"通顺"，所以肉眼 QA 抓不到，**只有对拍 token id 才能发现**。

### 修复
`decode_t1_wmma_launch.cu` 分发条件改为：
```cpp
if ((simt_on && !KInt8) || KFp8) {  // SIMT for bf16/fp16/q4_0/fp8; Int8Group64 stays on WMMA KInt8
```
并补注释说明原因与证据。备份无（改动小，git 无）；重编 compile/swap/link 全 rc=0，
exe `D:\ninfer-hip-migrate\build\ninfer_mini_nordc.exe` 191,205,888 B / 2026-10-27 14:01:52。
修后 int8 默认输出 = `40 5125 1017 579 1010 20684 ...`（与 WMMA 完全一致）✓

### 教训
1. 上一轮 HANDOFF_20261027b 里"+15%（26.08→30.18）"的战果**作废**，那是拿错误路径换来的速度。
2. 任何"跳过/切换内核"的开关，验收必须包含 **token id 对拍**，不能只看文本通顺。
3. bf16 与 int8 在 32K 都"看起来一样快"，但原因不同：bf16 走 SIMT（正确），int8 走 WMMA（正确但慢 2×）。

## 2. 修正后的 32K / 8K 基线（RX 9070 XT gfx1201，graph on）

| KV | 路径 | 8K decode | 8K prefill | 32K decode | 32K prefill | KV/32K |
|---|---|---:|---:|---:|---:|---:|
| **bf16** | SIMT | **36.63** | **834** | **32.23** | **672** | 2.21 GB |
| int8 | WMMA KInt8 | 34.87 | 724 | 27.68 | 397 | 1.11 GB |
| fp8 | SIMT | — | 63 | 29.72 | 63 | — |

结论：**当前最优正确配置 = bf16 KV（SIMT）**；int8 只在显存吃紧（>64K）时才用，代价约 −14%（32K 27.7 vs 32.2）。
显存账：bf16 KV 约 67.6 KB/token → 64K≈4.3GB、合计≈16.1GiB 已超 15.92 上限；
所以 **bf16 覆盖 ≲62K，128K 必须 int8（1.11GB@32K → 4.43GB@128K）**。

## 3. 32K 步时归因（新增两个消融开关后的硬数据）

新增开关（`text.cpp`）：`NINFER_SKIP_MLP=1`、`NINFER_SKIP_MIXER=1`（+- 跳过 mlp_tail / attn_mix+gdn_mix）。
跑法：`--tasks tasks_long.txt --ctx 32768 --max-new 20`。

| 配置 | decode | 步时 |
|---|---:|---:|
| base（broken int8 SIMT，仅用于消融相对量） | 32.05 | 31.20 ms |
| SKIP_MIXER（只剩 MLP+lm_head+norm） | 57.61 | 17.36 ms |
| SKIP_MLP + SKIP_MIXER（只剩 embed/norm/lm_head） | 764.78 | 1.31 ms |
| SKIP_ATTN（WMMA 路径，只砍 QK/PV） | 37.94 | 26.36 ms |

推导（32K）：
- **MLP 块 = 16.05 ms**（17.36 − 1.31），权重 ≈8.3 GB → **478 GB/s（84% of 569 可达）**，已接近上限。
- **GDN 块 = 9.0 ms**，权重+state ≈2.75 GB → **306 GB/s** ← **全链路最低效**。
- **attention = 4.67 ms（bf16 SIMT）/ 9.77 ms（int8 WMMA）**，bf16 时 2.21GB → 473 GB/s（83%）。
- lm_head 单发：682 MB / 1.31 ms ≈ **520 GB/s**（说明大 GEMV 本身没问题）。

合计（bf16 SIMT）= 17.36 + 9.0 + 4.67 = 31.03 ms ✓ 与实测一致。

### 由此确定的优先级
1. **GDN 路径 306 GB/s → 478 GB/s 可省 3.2 ms**（31.03 → 27.8 ms = **36 t/s**），且不需要碰 int8。
   48 层 × ~10 个小 kernel 的发射/碎片开销是主因（带宽时间只占 5.2 ms，实测 9.0 ms）。
2. **int8 的 SIMT 解码器**：int8 走 WMMA 比 bf16 走 SIMT 慢 2×（9.77 vs 4.67 ms，
   尽管字节只有一半）。补上 KInt8 后：32K int8 可望 ≈ 31 ms（32 t/s）且只占 1.11GB，
   **这是 128K 的唯一可行路线**（128K 时 WMMA 估算 26.36+4×9.77 = 65.4 ms ≈ 15.3 t/s；
   int8 SIMT 估算 26.36+4×4.0 = 42.4 ms ≈ 23.6 t/s）。
3. MLP 478→520 GB/s（对齐 lm_head）最多再省 1.3 ms。

## 4. 工具坑（新增）

- `probe_rebuilt/run_capture.py` 在生成文本含非 GBK 字符时抛
  `UnicodeEncodeError: 'gbk' codec can't encode character '\ufffd'` 并**吞掉整段输出**（rc 仍 0）。
  → 所有跑法都必须先 `$env:PYTHONIOENCODING='utf-8'`。之前多次"没有 finish= 行"就是这个。
- `--tasks tasks.txt` 不存在（静默失败）；`--tasks tasks_4k.txt --ctx 8192` 报
  `prepared prompt exceeds Engine max_context 8192`（实际 prompt≈5.6K，但需 ctx≥16384）。
  `tasks_short.txt`(16KB) 需 ctx≥8192；`tasks_long.txt`(86KB) 需 ctx≥32768。
- 本机 HIP SDK **没有 rocprofv3**（`C:\Program Files\AMD\ROCm\7.2\bin` 只有 52 个文件，含 hipInfo.exe），
  而 cudaEvent/同步在 CUDA graph capture 期间非法（`hipErrorStreamCaptureUnsupported`），
  所以**图内计时这条路彻底走不通**，只能靠 SKIP_* 消融。
- 源码树正确路径是 `D:\ninfer-hip-migrate\ninfer\src\...`（目录名 ninfer；不存在 infer\src）。

## 5. 复现命令

```powershell
$env:PYTHONIOENCODING='utf-8'
Set-Location D:\ninfer-hip-migrate
$exe='build\ninfer_mini_nordc.exe'; $m='E:\ninfer-models\qwen3_8_27b_gsq_iq3s.ninfer'
# 基线（bf16 最优）
python probe_rebuilt/run_capture.py $exe $m --tasks tasks_long.txt --ctx 32768 --max-new 20 --kv bf16
# 消融
$env:NINFER_SKIP_MIXER='1'; ... ; $env:NINFER_SKIP_MLP='1'; ...
```
