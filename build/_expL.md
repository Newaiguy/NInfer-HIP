## exp-L：warp 协作装载（smem 暂存）—— 否证，且 SASS 级取证证明 GEMV 与 old6 逐指令相同（2026-11-04）
- 假设：每个 lane 6 条窄 load（q0/q1/qh/sg/sc/d，110B 块内散列）导致 LSU 事务数偏高，是 500 GB/s 与 arena 575 GB/s 之间的差距。
- 实现（`NINFER_VEC_COOP`，`ggml_bridge_vec.cuh`）：每 warp 每 it 把 4 行各 440B 连续段用 lane 级 8B 合并 load 暂存到 smem（`__syncwarp` 后从 smem 调 `D::decode`），全局 load 指令从 24 条散列降为 8 条完全合并。
- 实测 1K 中位数：coop = **28.885** vs 基线 **28.823** ⇒ 中性偏差（+0.06）。**否证**：装载事务不是瓶颈，当前 load 已按扇区满用（8 lane × 8B = 64B 连续、sg 32B 连续）。
- **SASS 逐指令对比（决定性）**：`llvm-objdump -d --arch-name=amdgcn` 对 `kernel<IQ3_S,T=1,Fused,KS>` 统计，old6 与当前：
  - F0K5120：3452 vs 3453 条（差 1 条 v_add_co_u32）
  - F1K5120：1517 vs 1519；F0K17408：1842 vs 1843；F0K6144：3883 vs 3885
  差异全部是循环边界比较/地址加的 1-2 条，**热内核机器码等价**。脚本 `build\_sashist.py` / `_sashist2.py` / `_symdiff.py`（后者按 218 个 code object 逐符号比对，42 个 object 有字节差异，但 T=1 GEMV 实例无差异；有差异的是 GDN recurrent、prompt wmma、T>1 verify 实例）。
- 结论：old6 的 1.78 ms 优势不在 GEMV 内核机器码，也不在 launch 数（34466 相同）、VGPR（相同）、配置（startup 日志逐行一致）。**以当前内核结构已到 500 GB/s 的实际上限，调参与装载重构两个方向都关闭了。**
- 回滚：`git checkout -- ggml_bridge_vec.cuh`，默认配置重编恢复。
- 下一步唯一有量的线索：**GDN qkv/z 投影 4.70 ms 读 1.7 GB = 362 GB/s**，比 MLP 的 499 GB/s 低 27%（同样的 vec 内核、同样 K=5120），若能拉到 500 GB/s 直接省 **1.0-1.3 ms**，这是全轮最大单点机会（`ops/wrapper/gdn_input_proj.cpp:1157` dispatch_single_parent_snapshot，GGUF qkv rows=10240 + z rows=6144）。
