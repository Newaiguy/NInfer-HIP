## exp-M: T=1 行流 4→1（更多、更小的 block）—— 否证（-24%）

假设：GDN qkv(10240 行)/z(6144 行) 每层每 token 只发 320/192 个 group，被 `blocks = min(groups, resident*sm)` 截断后产生 1.67 遍的 grid-stride 不均（尾部 33% 空转），可解释 GDN 投影 415 GB/s vs MLP 499 GB/s。若把 `vec_step` 在 T=1 时从 4 降到 1，group 数 ×4（qkv 1280、z 768），每遍都是满波，理应消除不均。

实现：`ggml_bridge_vec.cuh:552` 新增默认关闭的 `NINFER_T1ROWS1` 分支 → `return Fused ? 1 : (T > 1 ? (T == 2 ? 2 : 1) : 1);`；只重编 `ops\linear\gguf\ggml_vec_iq3_s.cu`（必须同时 `-DNINFER_VEC_DEBUG_OFF`，否则 lld-link 报 `undefined symbol: g_vec_rdbg / g_vec_wdbg`），swap_lib + link_exe（`NINFER_NORDC=1`）。

实测（`build\_expm.py`，`[step-t]` 中位数）：
| 臂 | 基线 | rows1 | 变化 |
|---|---|---|---|
| 1K | 28.82-28.87 | **35.86** | −24% |
| 8K | 30.11（decode 33.07-33.45） | **37.06**（decode 26.93） | −19% |

结论：**否证，且是强否证**。这个内核是 ILP 敏感型——每 warp 一次推进的行数减半/减到 1/4，性能断崖。行流 4 是峰值（行流 8 早前 −6.4%，行流 2 +0.3-1.0% 噪声内，行流 1 −24%）。⇒ 「小 block / 满波」能提升 GDN 投影的解释不成立，qkv/z 的 320/192 group 不是 wave 量化损失。
副产物：该实验同时说明，GDN 投影 415 GB/s 与 MLP 499 GB/s 的 17% 差距不来自发射几何。

已恢复默认构建（exe 190,834,688 B，重测 1K 28.869 / 8K 30.111 复现基线）；`NINFER_T1ROWS1` 分支保留在源码中（默认关闭，与本文件其他 `NINFER_*` 宏同构）。
