# int4 KV 的 native s8 prompt attention — 移植规格（2026-10-28）

## 0. 结论先说
10/27 那份 s8 源码确实没留在任何备份里（`G:/ninfer-hip` 是 2026-10-01 快照，早于 10/27；
D 盘两个 .bak 都是同一份 bf16 版 41789B）。
**但不需要它** —— `prompt_i8.cuh` 就是同一套 s8 机制的完整模板，当时是照它改的。

## 1. 模板文件（当前树，22567 B）
`D:/ninfer-hip-migrate/ninfer/src/ops/softmax_attention/dense/causal_cache/prompt_i8.cuh`

结构锚点（行号为当前版本）：
- :20-49 常量与 smem 布局：Warps=16, Threads=512, Br=64, Bc=64,
  Groups=4（=> kKVCacheInt8Group=64）, DB16=128, RowTiles=4, DConsumers=4,
  QBytes=Br*D, QScaleBytes=Br*Groups*4, KBytes=Bc*D, VBytes=Bc*D,
  VStageBytes=Bc*D*2, PBytes=Br*Bc*2, ScaleBytes=2*Bc*Groups*2, StatsBytes=2*Br*4,
  **kCausalPromptI8SmemBytes == 92672**（static_assert :49）—— 注意 >64KB，必须 optin shared
- :51 `causal_prompt_i8_dequant_f16x8(const std::int8_t* codes8, ...)` —— **V 的 int8→f16 反量化，int4 版要替换**
- :68-69 `template <typename Geometry, typename Metadata> __global__ __maxnreg__(120) void causal_attention_prompt_i8_kernel(...)`
- :132 装 Q（`for (int row = warp; row < Br; row += kCausalPromptI8Warps)`，走 `causal_prompt_store_byte_swizzled`）
- :164-190 K 装载循环：`for (int chunk = tid; chunk < Bc * (D / 16); chunk += kCausalPromptI8Threads)`
  - :170 `kv_cache_int8_quant_scale_index<Geometry>(physical_page, kv_head, 0, key_l)`（G64 **float** 尺度）
  - :188 `kv_cache_int8_quant_code_index<Geometry>(physical_page, kv_head, d, key_l)`（1 byte/code）
- :286 **QK 走 `mma_s8(c0,c1,c2,c3, af[kk][0..3], bf[0..3], ...)`**（m16n8k32.s8）
- :388 V 反量化：`store_vec(dst, causal_prompt_i8_dequant_f16x8(&v_i8[key_l * D + d], vs));`
- :399-400 / :443-444 PV：`row_tile = warp % RowTiles`, `d_slice = warp / RowTiles`，:427 `mma_f16(...)`

## 2. 移植到 int4（rk4v4-e8）要改的点
int4 KV 的布局（见 `kv_cache_int4_*` 系列索引函数）：K 用 **G64 float 尺度 + 2 codes/byte**；
V 用 **G32 尺度 + 2 codes/byte**（K/V 尺度索引不同：
K 用 `kv_cache_int8_quant_scale_index`，V 用 `kv_cache_int4_value_scale_index`；
code 用 `kv_cache_int4_value_code_index`）。

改三处：
1. **K 装载（:164-190）**：每 byte 取 2 个 4-bit code，解包成 2 个 int8 写入同一个 swizzled tile。
   新增 `int4_unpack_i8x16(const std::uint8_t* packed, std::int8_t* out)`（把 16 个 byte → 32 个 int8，
   low nibble 在前、并做 (code - 8) 的零点平移，与 existing `kv_cache_int4_value_code` 保持一致）。
   K 的尺度索引不变（仍是 int8 的 G64 float）。
2. **V 装载（:179-190 的 K/V 共用循环 → 拆开；:388 的 dequant）**：
   V 用 G32 尺度 + int4 code，新增 `causal_prompt_int4_dequant_f16x8(...)`
   （结构照抄 :51 的 i8 版，只把 code 逐 byte 拆半并改用 G32 的 2 个尺度）。
3. **smem 规模不变**（KBytes/VBytes 都按 code 字节算，int4 解包后仍是 1 byte/code，
   所以 92672 不用改；但 `prompt.cu` 的 `cudaFuncAttributeMaxDynamicSharedMemorySize` 必须 >= 92672）。

注意：路由侧（`causal_softmax_attention.cpp` 的 width>16 Prompt 白名单 +
`NINFER_INT4_PROMPT_WMMA` 门控）以及 `prompt_bf16_wmma.cuh` 的 `bool KInt4` 模板形参
**已经在当前树里**，不需要重建；只要新增一个 s8-int4 内核并在路由处优先调用它。

## 3. >=64K 出现垃圾的候选原因（当时未定位，按可疑度排序）
1. **Q 的 int8 量化尺度溢出**：`kCausalPromptI8QScaleBytes` 是每行每 G64 组一个 float 尺度。
   int4 K 的数值范围比 int8 小（code 只 16 档），但 Q 是按 int8 量化的 ——
   长前缀时 Q 的离群值被压到 127 以外的饱和，会显著扭曲 score。建议改为**按 Br 行内 max 动态量化**并夹到 ±127，
   或对 QK 的 s8 结果乘回 `q_scale * k_scale` 时用 fp32 中间量（别用 half）。
2. **online softmax 的 split 数随前缀增长**，s8 版可能把 running max/sum 存在 half 里（i8 版是 float，需确认）；
   在 long-context 时 running sum 累积误差会放大。
3. **int4 的页内偏移**：rk4v4-e8 每页的 plane 数和 `paged_kv_element_offset` 与 int8 不同，
   若沿用 int8 的 offset 宏，在页号较大（>=64K 会跨更多页）时才暴露 —— 这与"32K 正确、64K 崩"的症状吻合。
4. V 的 G32 尺度与 G64 code 组号错位（只在长张量、跨组边界时错）。

## 4. 验证流程（必须按序）
1. 32K int4 prefill：期望 347 -> ~900（当时 s8 版实测 393 @32K，
   注意 393 是 chunk=1024 的旧值，本次目标先追平再说）。
2. **64K int4 必须逐 token 与 bf16-mma 版对照**（这是当时崩的地方）：
   `--tasks tasks_64k.txt --ctx 131072 --max-new 16 --kv rk4v4-e8`，
   比对 `===IDS===` 前 8 个 token 是否与 bf16/int4-bf16mma 版一致。
3. 128K 同上（`tasks_128k.txt`，约 30 分钟）。
4. 只有三者都通，才把 `prompt_bf16_wmma.cuh` 的 int4 分支默认切到 s8 版。

## 5. 现状与回退
- 当前 exe `build/ninfer_mini_nordc.exe` (193,592,832 B) 用的是 bf16-mma 的 int4 prompt 路径，128K 已验证正确。
- 备份：`build/ninfer_mini_nordc.exe.bak_int4s8`（当时 s8 版 exe）、
  `prompt_bf16_wmma.cuh.bak_int4bf16_20261027`（bf16-mma 版 header）。
- 新增文件一律放 `prompt_i8_int4.cuh`（不覆盖 `prompt_i8.cuh`），失败可整体删除回退。
