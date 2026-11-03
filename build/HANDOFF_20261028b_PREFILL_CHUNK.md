# HANDOFF 2026-10-28b — prefill 分块与显存墙（补 10-28 主文档）

## 1. 新事实：prefill 按 1024 token 分块，且块大小受 logits 缓冲限制

`EngineOptions::prefill_chunk` 默认 **1024**（`ninfer/include/ninfer/types.h:169`；serve CLI 有 `--prefill-chunk`，serve 默认也是 1024，要求 %128==0）。
mini harness 原本没有暴露它 —— 已在 `milestones/20260928_decode26_prefill431/probe/mini_main.cpp` 加 env 覆盖（备份 `.bak_pchunk_20261028`）：

```cpp
if (const char* pc = std::getenv("NINFER_PREFILL_CHUNK")) {
    const long v = std::strtol(pc, nullptr, 10);
    if (v > 0) { options.prefill_chunk = static_cast<std::uint32_t>(v); }
}
```
编译：`python probe_rebuilt/compile_abs.py "D:/.../mini_main.cpp" mini_main.obj`（注意必须给第二个参数 obj 名）→ `link_exe.py`。

### 实测（int4 rk4v4-e8，tasks_long.txt prompt=31483，ctx 32768）
| chunk | prefill t/s | decode t/s | 结果 |
|---|---:|---:|---|
| 1024（默认） | 347.22 | 29.58 | ✅ |
| 4096 | **377.83** | 29.53 | ✅ +8.8% |
| 8192 | — | — | ❌ `requested Engine runtime reservation requires 9364493056 bytes, but only 5155520512 bytes are available` |

### 显存墙的来源
单块 logits 缓冲 ≈ `chunk × vocab(248320) × 4B`：
- 1024 → 1.02 GB
- 4096 → 4.07 GB
- 8192 → 8.13 GB（直接超过可用额度）

**128K 上下文下连 4096 都过不了**：`--ctx 131072 --kv rk4v4-e8` + chunk 4096 → 需要 6,908,177,152 B，可用 5,155,520,512 B。
→ **128K 只能用 chunk=1024，prefill 锁在 ~70 t/s（127594 token 约 30 min）**。想让 128K prefill 变快必须先做 KV offload 或减小 logits 缓冲（例如只对最后 1 个位置算 logits）。

## 2. int4-s8 实验（已回退，勿重复）

把 int4 prompt QK 改走 native s8 MMA（K 用 `kv_cache_int4_unpack_i8x16` 展开、Q 用 `causal_prompt_store_byte_swizzled`）：
| 场景 | bf16-mma | s8 | 判定 |
|---|---:|---:|---|
| 32K prefill | 347.22 | 393.38 | +13% |
| 32K decode | 29.58 | 29.74 | ≈ |
| 64K (63805) | — | 246.59 | **输出垃圾** ```os / GET /v1/``` |
| 128K (127594) | 70.46 | 78.39 | **输出垃圾** ```tbbcg # 4dqNub``` |

→ 只在 ≥64K 崩，已回退到 `prompt_bf16_wmma.cuh.bak_int4bf16_20261027`（41,789 B / sha 353D80BC…）。回退后 exe = **193,557,504 B**，与已验证 128K 正确的旧版字节数一致。s8 版存为 `build\ninfer_mini_nordc.exe.bak_int4s8`。
未解点：读/写 offset 逐项自洽、529/31483 正确、63805/127594 错 —— 只与长度相关，怀疑 masked 分支或长 K 块循环的寄存器/越界问题。

## 3. 当前最终状态（2026-10-28）

| 场景 | KV | prefill t/s | decode t/s | 正确性 |
|---|---|---:|---:|---|
| ctx512 | bf16 | — | 36.4-36.9 | ✅ |
| 8K | bf16 | 829-830 | 36.6-36.7 | ✅ |
| 32K | bf16 | 672-674 | 32.0-32.3 | ✅ |
| 32K | int4 | 347 (chunk 1024) / 378 (chunk 4096) | 29.5 | ✅ |
| 64K | bf16 | — | — | ❌ 容量（bf16 KV 4.4GB + 权重 11.77 = 16.2GB 边缘） |
| **128K** | **int4** | **70.46** | **18.94** | ✅ 通顺 |
| 128K | bf16/int8 | — | — | ❌ 容量 |

## 4. 结论：三个目标各自的物理边界

1. **32K ≥35 t/s**：ARI 到顶 —— 整体有效带宽 433 GB/s（组件 373-522），IQ3_S 110B 块非 128B 扇区整数倍 → 格式上限 ~480；到 35 t/s（28.57ms）要求每个内核零浪费。**唯一出路是 spec 解码（MTP/DFlash2）**，官方同款 GSQ IQ3_S：3090 59.9→108.7→115.6（1.81×/1.93×），折算 9070 XT 32K 约 55 t/s、128K 约 70 t/s。
2. **128K**：已打通，19 t/s decode / 30 min prefill。prefill 想快必须动 logits 缓冲或 KV offload。
3. **256K**：int4 KV 8.86GB + 权重 11.77GB = 20.6GB > 16GB → **不做 KV offload 物理不可能**。

## 5. spec 解码的唯一阻塞点（需要转换器）

`--spec mtp|dflash|dflash2` 报 `error: Qwen3.5 config: missing component mtp`。
- `artifact/schema.cpp:88-94` `Directory::component` 抛错；`models/qwen3_5/config.cpp:48-54` 要求 `component.target == "text"`；`config.cpp:321-337` 再取 `mtp`/`dflash2` 并要求 architecture = `Qwen3_5MTP` / `Qwen3_5MoeMTP`。
- `artifact/binder.cpp:100` 只有一个 `reader_` → **component 必须在同一个 .ninfer 文件内**，引擎侧无法外挂 drafter。
- 当前 artifact `E:\ninfer-models\qwen3_8_27b_gsq_iq3s.ninfer` 的 components 只有 `["text"]`，provenance 指向 **无 -mtp 后缀**的源 GGUF → MTP 权重（layer 64 + nextn.eh_proj/enorm/hnorm/shared_head_norm ≈ 352MB）从未进入转换。
→ 必须用源 `E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp.gguf`（12,120,016,960 B，含 MTP）重转，由转换器写 mtp component。
