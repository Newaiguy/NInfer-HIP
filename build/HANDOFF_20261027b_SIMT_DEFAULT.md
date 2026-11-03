# HANDOFF_20261027b — 引擎侧优化 L1：SIMT decode attention 设为默认（+15%）

## 一句话
把 `decode_t1_wmma_launch.cu` 的 decode attention 从 WMMA 路线改为 **默认走 SIMT**，
32K int8 decode **26.08 → 30.01 t/s（+15%）**，文本输出不变（Paris 逐字对）。

## 动机（本轮实测发现）
32K 分解测量（`NINFER_SKIP_ATTN=1`）：
- 基线 26.08 t/s = 38.34 ms/step
- skip attn 36.63 t/s = 27.30 ms/step
- → **attention 占 11.04 ms/step（29%）**

且 attention **不是 KV 带宽瓶颈**：bf16 KV（4 倍字节）只让整步慢 3.7ms（38.34→42.03）。
KV 真实体量：`CausalD256H24Kv4`（q_heads 24 / kv_heads 4 / headDim 256），每 token 每层 2KB，
×16 全注意力层 = 32KB/token，32K ≈ 1.05GB，理论上限 1.7ms → 实测 11ms = **6.5× 浪费**。

根因是**并行度**：
- WMMA 路线 `grid(kv_heads, splits/4)` = 4 × 4 = **16 CTA**
- SIMT 路线 `grid(q_heads/2, splits)` = 12 × 16 = **192 CTA**

## 改动
文件：`ninfer/src/ops/softmax_attention/dense/causal_cache/decode_t1_wmma_launch.cu`
（`launch_partials()` 内的分发点，约 :53）

```diff
-    static const bool simt_on = [] {
-        const char* e = std::getenv("NINFER_ATTN_SIMT");
-        return e != nullptr && e[0] == '1';
-    }();
+    static const bool simt_on = [] {
+        const char* e = std::getenv("NINFER_ATTN_SIMT");
+        return e == nullptr || e[0] != '0';
+    }();
```

语义变化：默认走 SIMT；**`NINFER_ATTN_SIMT=0` 可回退 WMMA**。
注意 :332 那处同名 lambda 只控制一行 `[simt-launch]` debug 打印，**未改动**。

备份：`decode_t1_wmma_launch.cu.bak_simtdefault_20261027`

## 构建（单 TU 流程，照 HANDOFF §3.1）
```
python probe_rebuilt/compile_one.py "ops/softmax_attention/dense/causal_cache/decode_t1_wmma_launch.cu"   # rc=0
python probe_rebuilt/swap_lib.py      "ops/softmax_attention/dense/causal_cache/decode_t1_wmma_launch.cu"   # swapped ...
NINFER_NORDC=1 python probe_rebuilt/link_exe.py                                                             # linked: build\ninfer_mini_nordc.exe
```

## 实测（RX 9070 XT gfx1201, ROCm 7.2, int8 KV, graph on）
| 场景 | 改前 | 改后 | Δ |
|---|---:|---:|---:|
| 32K (ids_32768) prefill | 385.95 | 390.93 | +1.3% |
| **32K (ids_32768) decode** | **26.08** | **30.01** | **+15.1%** |
| ctx512 decode | 34.81 | 36.76 | +5.6% |
| ctx512 文本 | Paris | Paris（逐字一致） | — |

运行时确认：不带任何 env 时日志出现 `[simt-splits] engine_splits=16 override=0 launch=16`，
证明默认已切换。

## 回退
`NINFER_ATTN_SIMT=0` 环境变量即可，无需重编；或从 `.bak_simtdefault_20261027` 恢复后重编。

## 已知副作用
`NINFER_SKIP_ATTN=1` 只在 WMMA 分支实现（`zero_partials()`，约 :152），
**SIMT 成为默认后该诊断开关自动失效**；要再用需同时设 `NINFER_ATTN_SIMT=0`。

## 下一步（未做）
1. **权重路径占 71%**：graph on 下整步 27.2ms(ctx512)，估 GEMV ≈19.6ms(≈600 GB/s) + GDN ≈5ms + attn ≈2ms。
   `gguf_linear` 路径几乎无 tunable（`NINFER_GEMV_V16` 等是 Bonsai ternary 专用）。
   可试：`ggml_bridge_vec.cuh` 的 `kRows`(2→4) / `kVecWarps`(4→8) 提升 ILP。
   **注意改 .cuh 要重编 include 闭包（15 个 ggml_vec_*.cu 存根）**。
2. **无 graph 时每步 49.7ms vs graph 27.2ms** → 启动开销仍巨大，graph 覆盖是否完整值得查。
3. GDN 单步 12ms(no-graph) 偏高，需确认 graph 下真实占用。
4. spec 解码（`--spec mtp/dflash/dflash2`）全部报 `missing component`：
   源 GGUF 有 layer 64 + 4 个 `nextn.*` tensor（合计 ≈0.35GB），转换器未产出 → 由转换器侧补。
