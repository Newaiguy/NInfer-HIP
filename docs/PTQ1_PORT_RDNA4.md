# PTQ1 移植方案 v2（RDNA4 / gfx1201 实测版）

> **状态（2026-12-01）：搁置，0.2.0 作废。** 本文原计划作为 0.2.0 的主线；
> 实测 PTQ1_0 的瓶颈是 base-3 提取的 ALU 指令数（8K decode 24.7 t/s，PQ2 同族 36.1，
> GSQ GGUF 35.0），收益不足以支撑一次大版本，版本线回到 0.1.6。本文仅作存档与
> 条件化结论记录，不再作为路线图。


v1（`docs/PTQ1_PORT.md`）假设"照 T2 骨架重写 PTQ1 内核"。本轮把 AMD 侧的事实查清后，
这个前提**作废**：AMD 上要重写的内核，我们仓库里已经写好并跑通了；真正要改的是 PTQ1 的**存储格式**。

## 1. 实测到的事实（本机 gfx1201，ROCm 7.2，`-mno-wavefrontsize64`）

| 事实 | 证据 |
|---|---|
| 张量指令是 **WMMA，不是 MFMA** | `__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(short16 a, short16 b, float4 c) -> float4` 编译通过；`v_mfma_*` 是 CDNA（gfx908/90a/942）专有，RDNA 不适用 |
| 每 wave 32 lane，A/B 各 16 个 short、C/D 4 个 float | 上面 intrinsic 的参数/返回类型 |
| 无 `ldmatrix` | HIP 头里无对应内建；替代是转置 LDS 读（`ds_read_b64_tr_b16`，源码级接受，需汇编级复核） |
| 无 `cp.async` | 替代是 `global_load_lds_*`（同需复核）或 LDS 双缓冲 + `s_waitcnt` |
| 我们的仓库**已有** AMD WMMA 预填充内核 | `-DNINFER_HW_WMMMA`，PQ2 实测 `prefill=487.8` |
| 我们的仓库**已有** AMD SIMT 解码内核 | PQ2 实测 `decode=36.6` |

推论：**AMD 侧的 decode 36.6 / prefill 488 已经到手，只对 T2 布局（PQ2）成立。**

## 2. 根因（一句话）

PTQ1 的 24 B base-3 码 + 2 B high 平面：
- decode 每码 4 条整数指令（乘幂、掩码、乘 3、右移），PQ2 每码 2 条 ⇒ 实测 26 vs 36.6（比值 1.41，指令比 1.44）；
- 而且它**喂不进 WMMA**：`v_wmma_bf16` 要 short16 片段，base-3 必须先解成三值再摆成 fragment ⇒ prefill 只能走 SIMT 20 t/s，比 PQ2 的 488 慢 24×。

八种内核变体（占用率、tile-8/4、const/smem LUT、byte-per-lane、`ushort2` 打包）全部实测无效 ⇒ 26 是这种格式的天花板。

## 3. 方案：加载期把 PTQ1 重排成 T2 布局

在 `ninfer/src/artifact/materializer.cpp` 已经做过的"28 B 组 → 三平面"重排处再推进一步：
把 base-3 三值**解码**成真的 {-1,0,+1} 码，按 T2 的 2-bit 布局打包（128 码 = 32 B + 2 B scale = 34 B/组）。

- 权重：5.93 GB → 7.19 GB（+21%），与 PQ2 等大；
- 换来：**decode 直接跑现成 SIMT 内核（36.6）**，**prefill 直接跑现成 WMMA 内核（488）**；
- 不需要写任何新的 AMD 内核，不需要 MFMA/ldmatrix/cp.async 的移植；
- PTQ1 的 artifact 原样保留，只在加载期展开 ⇒ 不影响格式定义与分发。

替代方案（保留 5.93 GB）需要：新写 base-3 版 WMMA 加载器（每 K tile 32 B 输入解 128 码再摆 fragment）——
工作量数天，且 prefill 里每组多付 128×4 条整数指令，是确定性负收益。

## 4. 里程碑

| 里程碑 | 内容 | 验收门 |
|---|---|---|
| M1 | materializer 里 base-3 → 2-bit 重排（复用现有 28 B 解析），`--kv` 不变 | 输出与当前 PTQ1 版**逐 token 相同** |
| M2 | 走 T2 decode 路径 | 8K decode ≥ 34；prefill 不变 |
| M3 | 走 T2 WMMA prefill 路径 | 8K prefill ≥ 400 |
| M4 | 容量/兼容回归 | 262K 窗口、kvmem 归档、MTP 与 PQ2 同档 |
| M5 | 并入 0.2.0 | 文档 `CAPACITY.md`/`SPEED.md` 更新，发布需用户授权 |

M1 是与格式相关的唯一实质工作；M2–M3 预期是"打开开关"而不是写内核。

## 5. 风险

1. **显存涨 1.26 GB**：8K/32K 无影响，256K 档需重测归档预算。
2. 重排发生在加载期 ⇒ 加载时间增加约 0.3–0.5 s（一次性的，可接受）。
3. 若 `ds_read_b64_tr_b16` / `global_load_lds` 在 gfx1201 汇编层被拒，M3 退回"不做转置 LDS"
   的既有 PQ2 路径（已证明能到 487.8，只是少一层优化）。

## 6. 待用户确认

方案本质是**用 21% 权重量换掉 base-3 解码**，并在 AMD 上完全复用已验证内核。
若坚持保留 5.93 GB，则 decode 维持 26、prefill 需独立重写 base-3 WMMA 加载器（数天，负收益）。
