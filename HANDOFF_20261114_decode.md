# 交接：decode 提速 / MTP 深度 / 2^16 崩溃（2026-11-14 夜）

## 1. 现在的状态（可直接开工）

- 工作树 `D:\ninfer-hip-migrate`，分支 `opt/vec-txn`，基线提交 `a8788d6`（= 已发布的 0.1.2）。
- 冻结二进制：`build\infer_mini.exe` = **191,961,088 B**，sha256 `045f34fb4fc5706fb32a6fa8f5088c7ceabecfab865ad97b15202f19778555f0`。
  - 库：`build_nordc/ninfer_hip.lib`，`active=432 preserved=421 archive=465`。
  - 重建三件套：`python probe_rebuilt\compile_one.py <相对 ninfer\src 的路径>` → `python build\_rearchive_current.py` → `python probe_rebuilt\link_exe.py`。
  - `.cpp` 若要与 `.cu` 里的 bf16 符号互通，必须 `set NINFER_HIP_CPP=1` 再用 compile_one（否则链接报 `__hip_bfloat16` vs `__shim_nv_bf16` 未定义）。
  - vec 内核必须带 `-DNINFER_VEC_DEBUG_OFF`（否则 `undefined symbol: g_vec_rdbg / g_vec_wdbg`）。
- 回退点：`_bak_gdnpipe\20261114_1653\`（21 个文件 + `worktree.patch` + `RESTORE.md`）；单文件回退 `Copy-Item _bak_decode\*.bak` 或 `git checkout -- <file>`。

## 2. 本轮已落地（可验证的成果）

### 2.1 MTP 融合 pair（消掉一次 launch + fp32 中转）
`gguf_swiglu` 在 gate/up 是独立双绑定时会走「两次 gguf_project + fp32 gate_plane 中转」的慢路；`vector_swiglu`（一次 launch、bf16 epilogue）此前只有父张量 `[gate;up]` 才可达。

已改：
- `ninfer/src/ops/linear/gguf/ggml_bridge_internal.cuh`：`VecArgs` 加 `up_weight` / `up_row_bytes`。
- `ninfer/src/ops/linear/gguf/ggml_bridge_vec.cuh`：fused 分支可从第二条权重流读。
- `ninfer/src/ops/linear/gguf/ggml_bridge.cu` + `.h`：新增 `vector_swiglu_pair(...)`。
- `ninfer/src/ops/linear/gguf/gguf_linear.cpp`：双绑定且同量化类型时直接走融合路径。

效果：8k decode 36.48 → **36.93**（IDS 逐 token 不变）；`_gate.py --arms 8k` PASS。

### 2.2 MTP 深度实测（8k 档）
`--spec mtp` 下逐档扫（`tasks_t3kL.txt`，ctx 8192，IDS 全部与 AR 基线逐 token 相同）：
d2 79.50 / d3 84.33 / d4 95.30 / **d5 105.31** / **d6 106.98** / d8 79.82 / d12 75.25。
⇒ 默认 2 浪费约 32%。`build/_gate.py` 的 mtp 臂已从 `2` 改为 `5`，并给 mtp 单独放宽容差 `TOL_BY_ARM = {'mtp': 0.12}`（MTP 本身 ±5% 抖动）。门禁：`8k 35.58 / mtp 104.71 / 96k 25.19`，PASS。

### 2.3 长上下文（kvmem）MTP 实测
96K（`tasks_fw96k.txt`，98,155 token，ctx 100000，resident 32768 + archive 4096 MiB + retrieve）：
d2 **55.09** / d3 60.17 / d4 **61.85** / d5 崩。
32K：常驻 32768 时 d5 47.3；resident 20480 + kvmem 时 d5 52.8（召回命中）。

### 2.4 保护性修复（重要）
`ctx > 65536` 且 `draft ∈ {5,6}` 会崩（`0xC0000005`）/ 挂死。已在
`ninfer/src/models/qwen3_5/program/planning/startup.cpp` 的 Mtp 分支加拒绝：

```
error: MTP draft window 5/6 is not safe above 65536 context tokens; use 4 (verified) or set NINFER_MTP_ALLOW_UNSTABLE=1 when debugging the verify path
```

实测：`--ctx 100000 --draft-tokens 5` → rc=1 + 上述错误（不再是访问冲突）；同级 `--draft-tokens 4` → rc=0 正常出结果。
**这不是根因修复，是把静默崩溃变成显式报错**，让长上下文不会莫名死掉。

## 3. 未解决的根因（明天从这里接）

### 3.1 d5/d6 在 ctx>65536 崩
已排除（都实测过）：
- 不是 kv 召回：`NINFER_KV_RETRIEVE=0`、`NINFER_KV_REPLAY=0` 都仍崩；
- 不是 CUDA Graph：`NINFER_DECODE_GRAPH=0`（新增开关）仍崩；
- 不是 KV 池大小：resident 16384 / 32768 / 65536 都崩；
- 不是 prompt 长度：32k prompt 也崩；
- 不是常量写死：`kMaximumMtpDraftTokens=15`、`round_buffers.cpp` 全部由 `draft_window` 推导；
- 不是图 profile 端点缺失：本轮补了 `draft_window==6/7` 的 `add_shifted`（`graph_profiles.cpp`），**补完仍崩**（因为 eager 也崩，本来就不该指望它）。

已确定的特征（非常有价值的判据）：
- 边界正好在 **65536**：65536 正常、65537 挂死、81920+ 崩；
- **非单调**：ctx 100000 下 d2/d3/d4/d7 正常，**只有 d5、d6 崩**；
- 崩在 host（`0xC0000005`），不是 HIP 返回错误。

⇒ 下一个假设：verify 批量 `T = draft_window + 1` 在 **T=6 / T=7** 上落到了某个未特化/错位的实现。
建议的下一步（按顺序）：
1. `ninfer/src/ops/softmax_attention/dense/causal_cache/small_t_k8v4.cu:129-162` 的 `switch (invocation.width)` 已覆盖 1..8，先确认 `--kv rk4v4-e8` 走的确实是这个文件（另有 `small_t.cu` / `small_t_fp8.cu` / `small_t_nvfp4.cu`，同样 1..8）。
2. 在 `program/speculative/mtp.cpp` 的 `ops::speculative_prepare_verify_inputs` 前后打点，打印 `T/width/frontier/extent/envelopes`，用 ctx 100000 + d5 复现，取出崩前最后一组值。
3. 对照 `round_buffers.cpp:128-183` 的实际分配（`{columns,batch}` vs `{drafts,batch}` 的行/列顺序），确认写入索引 `row*draft_window + j` 与张量 extents 是否一致——**这里是最像的越界点**（MtpDecodeIngress 是 offsetof 共享缓冲）。

### 3.2 decode 效率（另一个战线，已有明确账）
- 纯流式下限：权重 11,755,300,864 B ÷ 实测可用 545 GB/s ≈ 21.6 ms ⇒ **46 t/s 是单流上限**；当前 8k AR 35.4，MLP 546 GB/s 已到顶。
- 分项（`NINFER_PROFILE_MIXER=1` + `NINFER_DECODE_GRAPH=0`）：attn 5.54 / gdn 12.90 / mlp 22.20 ms per step。GDN 里投影 5.25（590 GB/s，到顶）、ssmout 2.66（25 MB ⇒ 9 GB/s，**纯延迟**）、recurrent/chunk ≈5.0 ms（几十 MB ⇒ 5 GB/s，**纯延迟**）⇒ **约 7.7 ms 是延迟成本，是 next 优化目标**。
- 已排除：FUSED4、VEC_WAVES 2/3/4、warps=16、GDN DV2、地址离散、对齐、降频、工作集（详见各块记录）。

## 4. 明天开工第一步

1. 跑一次门禁确认冻结二进制没被昨晚的实验污染：`python build\_gate.py --arms 8k,96k,mtp`（期望 ≈ 35.5 / 25.2 / 104.7，PASS）。
2. 按 3.1 的三步定位 T=6/7 越界；修好后把 `startup.cpp` 的 guard 放宽，并把 `draft_tokens=0` 实现成 auto（≤65536 → 5，>65536 → 4）。
3. 修好后再复跑 `96k` MTP 矩阵（d2/d3/d4/d5），把 96K 的 61.85 往 90+ 推（当前 d4 是上限）。

## 5. 推荐配置（今天就能用，已实测）

```
set NINFER_KV_ARCHIVE_MIB=4096
infer-mini.exe model.ninfer --ctx 262144 --resident-tokens 32768 --sink-tokens 2048 ^
  --kv rk4v4-e8 --kv-retrieval 1 --spec mtp --draft-tokens 4
```
- 196K 540/29.8、250K 534/30.5、261K 534/29.8，全部命中；
- 96K + MTP4 = 61.85（d5 在修好前不要用）；
- `--ctx` 超过 65536 时 draft 上限就是 4；≤65536 可以用 5（8k 105、32k 47–53）。
