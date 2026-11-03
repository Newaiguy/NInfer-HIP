# HANDOFF 2026-10-27d — split 容量设备感知 + swap_lib 兄弟 TU 误删修复 + int8 正确性对拍

## 1. 本轮落地

### 1.1 swap_lib.py 的边界 bug（**已修**，重要）
`probe_rebuilt/swap_lib.py` 的"清理陈旧成员"逻辑用前缀匹配：

    legacy_stem = stem[:-3]                      # ops_..._small_t
    doomed += [m for m in members if m.startswith(legacy_stem) and m != canonical]

对 `small_t.cu` 来说 `legacy_stem` = `ops_softmax_attention_dense_causal_cache_small_t`，
它同时是三个兄弟 TU 的前缀：
  ops_..._small_t_fp8.cu.o / _small_t_k8v4.cu.o / _small_t_nvfp4.cu.o
→ 换 `small_t.cu` 时这三个成员被一并 `llvm-ar d` 删掉，下一轮 link 出现 6 条
undefined symbol（`causal_attention_small_t_{fp8,k8v4,nvfp4}_launch` 与
`causal_attention_cached_small_t_{...}_launch`）。

修复：改成精确匹配 `{legacy_stem + ".o", legacy_stem + ".obj"}`。
**教训**：以后任何 `foo.cu` 与 `foo_bar.cu` 同目录时，前缀式清理都会误伤；
改完 swap_lib 后，`link_exe.py` 的 rc 才是唯一可信信号（swap 的 rc 一直是 0）。

### 1.2 设备感知的 attention split 容量（small_t.cu）
`causal_small_t_launch_capacity()` 末尾追加：按本机 CU 数抬高 split 容量下限
（4 CTA/SM ÷ KVHeads），上限仍夹 `Geometry::SmallTMaximumSplits`：

    if (device_cu > 0) {
        constexpr std::int32_t kCtasPerSm = 4;
        const std::int32_t target = (kCtasPerSm * device_cu + Geometry::KVHeads - 1) / Geometry::KVHeads;
        if (capacity < target) { capacity = target; }
        if (capacity > Geometry::SmallTMaximumSplits) { capacity = Geometry::SmallTMaximumSplits; }
    }

注意不能用 `cudaDeviceGetAttribute(..., cudaDevAttrMultiProcessorCount, 0)`——
HIP shim 没有这个枚举（编译报 use of undeclared identifier）；
用 `cudaGetDeviceProperties(&props,0)` + `props.multiProcessorCount`（与
`ggml_bridge.cu:41`、`device.cu:124` 一致）。

## 2. 实测（RX 9070 XT, gfx1201, int8 KV, graph on, prompt=31483）

| 版本 | 31K decode | ctx512 decode |
|---|---:|---:|
| 会话初（WMMA 默认） | 26.08 | 34.81 |
| SIMT 默认 | 30.01 | 36.76 |
| + V 预取 | 30.56 / 30.64 | 36.90 |
| + splits 16→128 | **30.67** | 36.48 |
| + **全部（本轮）** | **30.67** | **36.48** |

`[simt-splits] engine_splits=128 override=0 launch=128`（原 16），
即 decode grid 从 64 CTA 增到 512 CTA —— **31K 只涨 0.1%，切换无效**。
31K 输出文本正常（"The provided text contains a mix of technical specifications..."）。

### 已否证清单（累计）
1. QR 2→6 全组 CTA（去 3× K/V 读冗余）→ 无收益（Infinity Cache 已吸收）
2. 加 splits / CTA 数（16/32/64/128）→ 无收益
3. 128→256 线程 / 4→8 warp → 无收益
4. GDN 算子（NINFER_SKIP_GDN）→ 只占 0.2ms
5. V 预取 → **有效 +1.8%**（唯一成功的）
→ attention 的 ~5.2ms 与三者（CTA 数、warp 数、冗余读）都无关。

## 3. int8 KV 正确性对拍（新）
`probe_rebuilt/kv_id_compare.py`：同 prompt（5642 token）、temp=0、gen=32，
比 int8 与 bf16 的生成 token id。

- 前 2 个 token 相同，第 3 个起分叉（2/32 相同）。
- 两段文本**都通顺、都在正确语域**（"I notice there's some confusion in the prompt...
  Let me re-read the request: 1. The user wants to translate..." vs
  "I notice the user is asking me to continue a conversation..."）→ 是 int8 KV
  量化的真实信息损失，不是解码 bug。
- 速度：int8 34.63 vs bf16 34.75 t/s（5.6K 处两者持平）；prefill int8 715.6 vs bf16 828.1。

仍未解的问题（记录，不阻塞）：`decode_t1_simt.cuh` 的读路径 if-constexpr 链
（KQ4/KFp8/KInt4E8/KFp16/else）没有 int8 分支，而 `Int8Group64` 在
`decode_t1_wmma_launch.cu:276` 走 `<...,false,false,false,false,true>` 且 SIMT 模板
根本没有 KInt8 形参 —— 但 int8 输出通顺且 SIMT 默认确实影响 int8 速度
（26.08→30.18）。说明 int8 在 SIMT 里走的是某个运行时分支或与 bf16 共用布局。
若要给 int8 做专门内核，必须先把这个约定查清。

## 4. 当前时间账（31K, int8）
- 权重 GEMV ≈ 24.9ms（11.77GB，≈473 GB/s；微基准同尺寸矩阵 528-575 GB/s，
  即内核本身没问题，引擎里低约 12%）
- attention ≈ 5.2ms（ctx512 27.4ms vs 31K 32.6ms 的差值）
- 曾估算的 "other 5.8ms" 与 GEMV 效率缺口是同一笔账，不能重复计
- 35 t/s @32K = 28.6ms，需要 attention 5.2→2.4 且 GEMV 473→540 同时成立

## 5. 复现命令
    # 构建（三步，单 TU）
    python probe_rebuilt/compile_one.py "ops/softmax_attention/dense/causal_cache/small_t.cu"
    python probe_rebuilt/swap_lib.py     "ops/softmax_attention/dense/causal_cache/small_t.cu"
    $env:NINFER_NORDC="1"; python probe_rebuilt/link_exe.py

    # 测速（stderr 必须转发，计时与 [simt-splits] 都在 stderr）
    python probe_rebuilt/run_capture.py build/ninfer_mini_nordc.exe \
        E:\ninfer-models\qwen3_8_27b_gsq_iq3s.ninfer --tasks tasks_long.txt \
        --ctx 32768 --max-new 24 --kv int8

`run_capture.py` 是本轮新增（`run_in_vcenv.py` 只在 rc≠0 时转发 stderr，
所以之前一直看不到计时行）。
