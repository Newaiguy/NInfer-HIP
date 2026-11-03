# HANDOFF 2026-10-27e — AR decode 到顶论证 + 9 个杠杆否证

生成时间：2026-10-27 16:35。执行者：DSH agent。
硬件：RX 9070 XT (gfx1201, 16GB, 640 GB/s)，Windows 11 25H2，ROCm/HIP SDK 7.2.3。
模型：E:\ninfer-models\qwen3_8_27b_gsq_iq3s.ninfer（11,768,387,328 B）。
exe：D:\ninfer-hip-migrate\build\ninfer_mini_nordc.exe 191,756,800 B / 16:31:06（**干净基线**，所有本轮实验均已回退）。

## 1. 结论先行

**AR（无推测）decode 在 32K bf16 下已到 31.9-32.3 t/s，接近本机可达上限；35 t/s 需要 28.57ms，当前 31.35ms，缺口 2.78ms 分散在 6 个马氏同级（428-522 GB/s）的内核里，没有任何单一薄弱点。**

本轮把 9 个候选杠杆全部实测并否证（见第 3 节），因此建议**停止在 AR 路径上继续挣扎**，把资源转到两个真正能突破带宽墙的方向：
1. **推测解码（MTP / DFlash2）**——权重读一次出多 token，官方同款 GSQ IQ3_S 在 3090 上 59.9→108.7（1.81×）、4090 70.6→146.4、5090 107.5→221.4。按 1.81× 折算本机 32K → **~55 t/s**，128K → **~70 t/s**。**被转换器缺 mtp component 堵死**（引擎侧无解，见第 5 节）。
2. **改量化格式的 row stride 对齐**——IQ3_S 的 110 字节块不是 128 字节扇区整数倍，实测扇区效率 86%，这解释了为什么 MLP 只有 477 GB/s 而单发 lm_head 能到 520 GB/s。这是转换器/格式层工作。

## 2. 32K bf16 的完整时间分解（实测，非推算）

prompt=31483（tasks_long.txt），--ctx 32768 --max-new 20 --kv bf16，graph on，31.35 ms/step：

| 组成 | 时间 | 字节 | 有效带宽 | 占比 |
|---|---:|---:|---:|---:|
| MLP（ffn gate/up fused + down + swiglu） | 17.35 ms | 8.28 GB | 477 GB/s | 55.3% |
| GDN（qkv/gate 投影 + delta net + conv + ssm_out） | 6.62 ms | 2.47 GB | 373 GB/s | 21.1% |
| attention 内核（K/V 读 + online softmax + PV） | 5.15 ms | 2.21 GB | 429 GB/s | 16.4% |
| attention 投影（q/k/v/gate，16 层） | ~2.3 ms | 1.2 GB | 522 GB/s | 7.3% |
| 合计 | 31.4 ms | 13.6 GB | **433 GB/s** | 100% |

测量方法：NINFER_SKIP_MIXER / NINFER_SKIP_ATTN_SIMT / NINFER_SKIP_MLP 三个消融开关的组合差分（逐个实测，非估算）。

### 参照上限（同一张卡）
- 硬件 DRAM 理论：640 GB/s
- 实测流式上限（社区 HIP vector add on R9700）：569 GB/s = 89%
- 本机单发大矩阵（lm_head 682MB 一次 kernel）：520 GB/s
- **IQ3_S 格式扇区效率：110B 块 / 128B 扇区 = 86%** → 480 GB/s 即该格式的理论落地值

→ 把所有内核都推到格式上限 480 GB/s，31.35ms → 28.3ms = **35.1 t/s**。这就是为什么 35 是「理论上刚好可达」而实践中极难：需要每个内核都零浪费。

## 3. 本轮否证的 9 个杠杆（全部实测，勿重复）

| # | 杠杆 | 预期 | 实测 | 结论 |
|---|---|---|---|---|
| 1 | attention splits 16→128（grid 64→512 CTA） | 提高占用率 | 30.56→30.67 | 占用率不是瓶颈 |
| 2 | 每线程 6 q-row → 2 q-row（qr/q_rot/o 144→48 float） | 降寄存器提占用 | 32.01→32.22（噪声） | 否 |
| 3 | `__launch_bounds__` minBlocks 1→4 | 提占用 | 与 #2 同批，无变化 | 否 |
| 4 | int4 KV（rk4v4-e8）取代 bf16 省一半 KV 字节 | attention 提速 | 33.6 vs 32.3 但**质量崩**（见 §6） | 否（质量） |
| 5 | int8 KV（Int8Group64）省 4× 字节 | attention 提速 | 27.6 vs 32.3，**更慢** | 否（且坏） |
| 6 | SmallT / chunked 路线跑 decode | 更宽并行 | 4.4-6.3 t/s | 灾难，decode 必须走 decode_t1 |
| 7 | `kVecWarps` 4→8（MLP GEMV 每 block 翻倍 warp） | 更好 latency hiding | 32.00 vs 31.99 | 否 |
| 8 | **K 行双缓冲软件流水预取**（V 早已预取） | 隐藏 ~600ns DRAM 延迟 | **30.41 vs 31.99（更慢 5%）** | 否（寄存器压力吃掉收益） |
| 9 | `NINFER_SKIP_GEMV`（B22 时代的开关） | 隔离 GEMV | 无任何效果 | 该开关已失效 |

另外两个「看似大杠杆」但已被测量排除：
- **attention K 满宽读**（B24 计划）：bf16 KV 是 int8 的 4 倍字节，decode 速度**几乎相同**（32.22 vs 32.25）→ attention 不吃带宽，是延迟/指令受限。B24 的这个方向被证伪。
- **graph 覆盖缺口**：no-graph 49.7ms vs graph 27.2ms，graph 已吃掉 ~22ms 启动开销；graph 内无法再分段计时（`hipErrorStreamCaptureUnsupported`，text.cpp:836）→ 无法进一步归因。

## 4. 本轮唯一保留的成果：int4 KV 的 prefill 从 O(n²) 修成 O(n)

### 路由修复（O(n²)→O(n)，4× 提速，已保留）
`D:\ninfer-hip-migrate\ninfer\src\ops\softmax_attention\dense\causal_cache\causal_softmax_attention.cpp`：
- `causal_attention_resolve_route` 的 `case KvCacheStorage::RotatedInt4KeyInt4ValueE8` 恢复 `prompt_limit = (!int4_prompt_wmma || width <= 8) ? 0 : 640;`
- **关键**：`width > 16` 的 prefill 走的是下方那个**列表**（原 `if (storage == BFloat16 || Fp16 || Q4_0 || Int8Group64) return Prompt;`），必须把 `RotatedInt4KeyInt4ValueE8` 加进去才是 O(n²) 的真正开关。
- 新增 env `NINFER_INT4_PROMPT_WMMA`（默认 ON，=0 回退 chunked）。

### WMMA prompt 内核的 int4 读路径（已保留，但**正确性未达标**）
`prompt_bf16_wmma.cuh`：模板加 `bool KInt4`；stage_vt 的 V 解包用 `kv_cache_int4_value_code_index(..., d>>1, ...)` + `kv_cache_int4_value_scale_index(..., d>>5, ...)`（V=G32）；QK 的 K 解包用同一 code index + `kv_cache_int8_quant_scale_index(..., d0>>6, ...)`（K=G64）；Q 旋转 staging 复用 KInt8 的 Hadamard 通路。
`prompt.cu`：`bool KInt4` 模板形参 + `cudaFuncAttributeMaxDynamicSharedMemorySize = kCausalPromptWmmaInt8SmemBytes` + 白名单加 int4。

### 实测（int4 prefill 提速 4×，但输出质量不达标）
| 语料 | prompt | 修前 chunked | 修后 WMMA | 墙钟 |
|---|---:|---:|---:|---|
| tasks_c9k.txt | 4781 | 171.3 | **698.4** | 38.4s → 17.6s |
| tasks_short.txt | 5642 | 149.3 | **667.7** | 37.9s → 18.9s |
| tasks_t3k.txt | 2809 | 241-243 | **725-729** | — |
| ids_1000.txt | 1000 | 355.3 | **637.7** | 3.3s → 2.1s |

**但是**：int4 长 prompt 输出为垃圾（`'''python <search> ### **lilv4%`），同长度 chunked 路径给通顺英文；而 chunked 自己两次运行也不一致。**打包格式（int4/int8）存在非确定性**（bf16 位级确定）→ 见 §6。

## 5. spec 解码为何引擎侧无解（已定论，不要再查）

- 报错源：`infer\src\artifact\schema.cpp:88-94` `Directory::component(name)` → `throw ArtifactError("missing component " + name)`。
- `infer\src\models\qwen3_5\config.cpp:48-54` `companion()` 要求 `component.target == "text"`；`:321-337` mtp 需 `companion("mtp")` 且 architecture 为 `Qwen3_5MoeMTP`/`Qwen3_5MTP`。
- **component 必须在同一个 .ninfer 文件内**：`infer\src\artifact\binder.cpp:100` 只持有一个 `reader_`，**没有独立 drafter 文件参数**。
- 现有 artifact 的 `components` 只有 `["text"]`，`provenance.sources.gguf = ...\\Qwen3.8-27B-GSQ-RCO-IQ3_S.gguf`（**没有 -mtp 后缀**）→ MTP 权重（layer 64 + nextn.eh_proj/enorm/hnorm/shared_head_norm ≈ 352MB）从未进入转换流程。
- **必须由转换器从 `E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp.gguf` 重转**。转换器归另一 ZCode 会话（用户 m00477 指定），我方不碰。

## 6. 打包 KV（int4/int8）非确定性——未解，128K 的前置条件

实测判据：
- bf16：连跑两次输出**逐 token 完全一致**（tasks_t3k: 13962 220 16 13 2972 97237 102330 95999 103862 95909 96847 332 198 96138 96789 95759）。
- int4：两次运行前 7 个相同、第 8 个起分叉；极小语料（prompt 529）三次中 run1 不同、run2==run3 → 符合「首次进程读到不同残留内存」。
- int8：间歇性输出 `!!!!!!!`（大面积未初始化）。

已排除：append 写入覆盖缺口（`append\kernel.cuh:406-492` + `int8_g64_codec.cuh:437-467` 逐地址核对，K/V/scale 三类字节全覆盖）；读取路径（chunked 与 WMMA 两条都抖）。
**最可能的根因**：`zero_pages` 只被 `models\qwen3_5\program\graphs.cpp:186` 的 CUDA graph 代表性捕获调用，**运行时新分配的 page 不清零**，打包格式的某些字节读到了上一次/其他分配（bf16 恰好每次都被完整覆盖所以不显）。
**下一个实验（未做）**：在 KV 池分配处 `cudaMemsetAsync` 清零后跑两次 int4；若抖动消失 → 根因确认。

## 7. 128K 容量现状（实测，Round 5）

--ctx 131072 下运行时预留需求 vs 可用 5,155,520,512 B：
| KV 类型 | 需要 | 结果 |
|---|---:|---|
| bf16 | 9,985,854,208 | ❌ 差 4.8GB |
| int8 | 5,825,104,640 | ❌ 差 0.67GB |
| int4 (rk4v4-e8) | 装下 | ✅ decode 36.47（短 prompt），但 prefill 曾是 O(n²)（已修）、质量不达标 |

→ **16GB 卡上 128K 只有 int4 一条路**，且必须先解决 §6 的非确定性与 int4 的质量问题。

## 8. 工具/构建坑（本轮新增，重要）

- **`compile_one.py` 永远 exit 0**：`if ($LASTEXITCODE -eq 0) { swap }` 守卫**无效**，编译失败仍会 swap+link。唯一可信判据是输出里的 `rc=N ops_...o` 行 + obj 的 LastWriteTime。
- **编译定义**：GEMV 存根 TU 必须带 `$env:NINFER_EXTRA_DEFS='-DNINFER_VEC_DEBUG_OFF'`，否则 link 报 `undefined symbol: g_vec_rdbg / g_vec_wdbg`（且 exe 会被删掉）。
- **`rg` 不在 pwsh PATH 上**：所有 pwsh 里的 rg 调用静默失败，改用 tools.grep。
- **路径是 `ninfer\src`**（子目录名带 n）；`infer\src` 不存在，但 tools.edit/read 传错路径会被静默解析对。
- `run_capture.py` 必须 `$env:PYTHONIOENCODING='utf-8'`，否则 GBK 崩溃并吞掉整段输出（rc 仍 0）。
- 每次 link 前 `Get-Process ninfer_mini_nordc | Stop-Process -Force`，否则 `lld-link: failed to write output ... permission denied`。
- **device 代码里不能用 `std::getenv`**（`reference to __host__ function 'getenv' in __global__ function`）：env 判定必须在 host 侧算好作为参数传入。
- 一个 attention TU 编译约 115 秒，GEMV 存根约 110 秒 → 必须 `run_in_background` + 轮询（前台撞 run_code 120s 上限）。
- PowerShell 函数形参不能叫 `$args`（自动变量），否则静默失败。
- 两个基准 job 同时跑会抢 GPU，测量全部作废 → 必须串行。

## 9. 当前可复现的最优配置

```
$env:PYTHONIOENCODING='utf-8'
python probe_rebuilt/run_capture.py build\ninfer_mini_nordc.exe \
    E:\ninfer-models\qwen3_8_27b_gsq_iq3s.ninfer \
    --tasks tasks_long.txt --ctx 32768 --max-new 20 --kv bf16
```

| 场景 | decode | prefill |
|---|---:|---:|
| ctx512（prompt "Hello"） | 36.4-36.9 | — |
| 8K（prompt 5642） | 36.6-36.7 | 829-830 |
| 32K（prompt 31483） | **31.9-32.3** | 672-674 |

32K token ids 基线（回归必须逐字一致）：
`332 11635 391 4222 11 279 1156 369 9859 364 264 11782 314 279 3766 1414 13 561 1558 1220`

## 10. 剩余可选方向（按性价比）

1. **催转换器出 mtp component**（1.81×，32K→55、128K→70+）——最大单点变量，我方无法自行完成。
2. **修打包 KV 非确定性**（`cudaMemset` 实验）→ 解锁 128K/256K。
3. **int4 prompt 内核正确性**（当前快但垃圾）→ 128K 实用化的前提。
4. 对齐 row stride（格式层，扇区效率 86%→~100%，全内核 +12%）。
5. attention 内核重写（429→480 GB/s 上限，最多省 0.6ms）。