# HANDOFF 2026-11-01 — DFlash2 草稿恒 0：已锁进 V 段 B 分片垃圾

## 0. 今天做到哪（一句话）
DFlash2 的 Q 段（rows 0..4095）/K 段（4096..5119）投影正确，**只有 V 段（rows 5120..6143 = CTA 320..383）的 MMA 累加器炸成 1e23~1e30/NaN**；已用内核级打点证明「权重、scale、激活暂存都正确」，问题在 V 段的 B（激活）分片读到了未写入的共享内存。明天接着跑已经编好的 `[ksw15]` 探针即可定位到具体地址。

## 1. 决定性数据（本机实测，内核打印 -DNINFER_KSPLIT_DBG）
打点位置：`D:\ninfer-hip-migrate\ninfer\src\ops\linear\q8\q8_ksplit_mma.cuh`
- `[ksg]`（group 循环内，warp15 lane0，blk 0 与 320）打印 top/bot scale 的 fp16 bits 与换算值，以及 `group_acc[0][0..3]`：
  - blk=0 g=0: tb=18ea bb=151a ts=0.002399 bs=0.001245 ga0=-3.66 ga1=87.87 ga2=-282.63 ga3=10.03 （全部正常）
  - blk=320 g=0: tb=14f2 bb=1859 ts=0.001207 bs=0.002123 ga0=7.67e23 ga1=148.35 ga2=-1.89e23 ga3=-109.02
  - blk=320 g=1: ga0=-4.04e30 ga1=-8.79 ga2=-1.16e31 ga3=-227.00；g=2/3/4 同样爆
  ⇒ **scale（fp16）读得对、每轮数值都合理；爆的永远是 ga0/ga2（同一列 2c，两行 r 与 r+8），ga1/ga3（列 2c+1）一直正常** ⇒ B（激活）分片里「列 2c」是垃圾，A（codes）不可能给出 NaN/1e30。
  ⇒ 爆的数值每次运行都不同（1e23/1e27/1e30 乱跳）⇒ 读的是未初始化/残留显存。
- `[kssum]`（store 前）：blk=0 lane0 = 0.093802 2.407617 -3.017256 2.771119；blk=320 lane0 = inf / -0.365 / -9.2e32 / -2.75（跨运行不稳定）。
- `[kspart]`（partial 归约原始值）：blk=0 p1=0.195 p2=0.045 p3=0.225 p4=-0.686 p8=-1.544 p15=0.085；blk=320 p15=-nan(ind)（另一次 337.506）⇒ 异常集中在 **warp 15 的分片**。
- `[ksact]`（tid 0 视角，第一次 cp_wait+syncthreads 之后）：blk 0/319/320 三者 `w0=-0.0420 w8=0.0159 w15=0.3027 w15c1=0.2471` 逐位相同；`[ksdbg]` 三个块的暂存激活也逐位相同，blk320 codes=d5153d1a（与 artifact 文件 v-row0 首字节一致）。
- 已排除：artifact 权重内容（device 直读 codes=d5153d1a190241ab、scales raw d017 6118 8319 6717）；v-row0 全 160 个 group 的 scale（file 直读 max 0.00321 min 0.00109）；显存别名（x=0x69CEFA000 q=0x69CF05400 k=0x69CF0D400 v=0x69CF0F400，codes=0x3BCBF0000 scales=0x3BE9F0000，无重叠）；`row_policy.weight_row` 行映射（codes 用同一函数且对得上文件）。

## 2. 已经编好、还没跑的下一步探针（明天第一件事）
`q8_ksplit_mma.cuh` 里新加的 `[ksw15]`：由 **tid==480（warp15 lane0）自己**打印它的 `b_shared[15][0..3]`、`[15][8..11]`、`[15][64]`，条件 blk 0 或 320。
- 若 blk320 的这 8 个值也是 0.3027 之类的合理激活，而 ga0 仍爆 ⇒ 说明 ldmatrix 读的地址与我算的 `br*kTileK + q8_ksplit_swizzle_64(br, ks*16+b_koff)` 不一致（查 swizzle/br 映射）。
- 若这 8 个值是垃圾/0 ⇒ 说明 warp15 的 `stage_x` 没写进去（查 `items_per_split = stage_columns*(kTileK/8)` 与 `live_columns`、`cp_async_zfill` 的 pred、`cp_wait<0>` 时序）。
构建/跑：见 §4 的 _kb2.bat + _kd2.bat。

## 3. 代码事实（勿再重查）
- 形状：`is_dflash2_shape` 要求 input_rows 5120 / query_rows 4096 / kv_rows 1024 / parent_rows 6144 / padded_k 5120（`ninfer/src/ops/attn_input_proj/q8/q8_attn_input_plan.cpp:72-75`）；cols 1..48 走 DFlash2SmallT。
- 启动器：`q8_dflash2_attn_input.cu:30-54` 的 `launch_small<4,true>`（kExactLaunchers[3]），`Schedule = Q8KSplitSchedule<16,8,2,Direct>` ⇒ kGroupK=1024、kRowsPerCta=16、kBlocks=384、kThreads=512、kTileK=64、kWarps=16、kNt=1。
- 输出 tile：`q8_rowsplit_output.cuh:64-84` 的 `Q8SplitOutput3<4096,1024,1024>::tile()` 返回 `{out2, leading_dim=1024, parent_row_begin=5120}` ⇒ V 段写 config 为 `data + col*1024 + (row-5120)`。
- lane 映射：`gid=lane>>2`(0..7)、`lid=lane&3`、`b_rin=lane&7`、`b_koff=((lane>>3)&1)<<3`、`warp_koff=k_split*64`；acc 布局 x=(r,2c) y=(r,2c+1) z=(r+8,2c) w=(r+8,2c+1)。
- scale：`if (lid<2)` 用 `scale_row = weight_row(cta_row0, gid+lid*8)` 读 4B（两个 fp16），再 `__shfl_sync(kMask, ..., lane&~3)` / `(lane&~3)+1` 广播 top/bot；kMask=0xffffffff。
- 归约：奇数 warp 写 partial → syncthreads → 偶数 warp 读伙伴并相加（非 0 号写回）→ syncthreads → k_split==0 累加 split=2,4,..,14 → store。partial 与 staging 同 union。

## 4. 跑测/构建工具（今天的真实状态，踩过的坑）
- 编译单个 TU：`$env:NINFER_EXTRA_DEFS='-DNINFER_KSPLIT_DBG'` 后用 `D:\anaconda3\python.exe probe_rebuilt\compile_one.py ops\attn_input_proj\q8\q8_dflash2_attn_input.cu`，**现在要 5-6 分钟**（打印让编译变慢），判据只有一行 `rc=0 ops_attn_input_proj_q8_q8_dflash2_attn_input.cu.o`；必须 run_in_background + 轮询（前台 120s 必被 promote）。
- 换库+链接：`D:\ninfer-hip-migrate\build\_kb2.bat`（swap_lib → `set NINFER_NORDC=1` → link_exe → 打印 KB2_DONE），约 60-90 秒。
- 跑 dflash2 探针：`D:\ninfer-hip-migrate\build\_kd2.bat`（**唯一用对模型路径的**），模型 `E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer`，参数 `--tasks tasks_cp8km.txt --ctx 16384 --kv rk4v4-e8 --max-new 6 --spec dflash2 --draft-tokens 3 --no-graph --lm-head-draft`，日志 `build\_kd2.txt`，约 60-70 秒。
- ⚠ `build\_ksdbg.bat` / `_ksrun.bat` / `_kd1.bat` 里的路径是 **E:\infer-models（错，少一个 n）**，跑起来直接 `error: E:\infer-models\...: open: No error` + rc=1 —— 别再用它们。
- ⚠ pwsh 里 `cd /d X` 会报 `Set-Location : 找不到接受实际参数“/d”`；一律用 tools.pwsh 的 `workdir`。
- ⚠ 并行编译会互相拖死：clang 单进程能吃到 400+ 秒 CPU 还不出结果。**同一时刻只允许一个编译**；发现耗时异常先 `Get-Process clang,hipcc` 看是否有残留并清掉。
- 日志一律 `D:\anaconda3\python.exe` + utf-8 读（脚本 build/_dfw19..24.py 系列）。

## 5. 当前树里的临时探针（发布前必须清）
- `q8_ksplit_mma.cuh`：`NINFER_KSPLIT_DBG` 门控的 `[ksact]`/`[ksdbg]`/`[ksg]`/`[kspart]`/`[kssum]`/`[ksw15]` 打印（编译期开关，默认不进产物）。
- `models/qwen3_5/execution/draft.cpp`：`NINFER_DFLASH_PROPDBG` 门控的 `[wkv]`/`[wkvs]`/`[wkvc]`/`[wptr]`/`[trunk]`/`[prop-*]`。
- `ops/linear_topk/ternary.cu`、`linear_topk.cpp` 的 rdbg 形参与 `[ltk-*]` 打印。
- 生产二进制已恢复成 pre-r6 发布版：`build\infer_mini_nordc.exe` = 193,540,096 B / sha256 A563ED6F…5EAD8B（今天最后一次调试构建是 205,486,592 B，已覆盖回去）。

## 6. 已修好、不要回退的东西
- `ops/linear_topk/ternary.cu` 的 `insert_candidate` 移位 bug 已修（`if (key==0ull) return; if (key<=keys[n-1]) return;` 再逐位右移插入）——修复后 key0/key1/key15 按行递减。

## 7. 总目标（未变）
128K 可用 + 逼近硬件极限 + MTP/DFlash2 净赚；发布门槛仍是 prefill 追平 llama（65K 752 / 126K 575，现状 549/362）。

---

## 2026-11-02 结论（已修）：dflash2 V 段数值爆炸 = q8 ksplit 的共享内存陈旧读

根因：`ninfer/src/ops/linear/q8/q8_ksplit_mma.cuh` 的 `stage_x` 只暂存 `ActiveCols`
（或 `live_columns`）列，但 MMA 吃满整个 `kTileCols` 列 —— 未暂存的列读到的是上一次
launch 残留在共享内存中的数据。dflash2 的 attn_input 是 Columns=4 / Capacity=8，于是
8 列里有 4 列是陈旧值（bf16 解释出来可以到 1e35 甚至 inf），把整条 V 输出打爆。

证据链：
- `[ksmax]`（warp15 自己的 64 个暂存值）在 blk 0 与 blk 320 完全相同且正常 ⇒ 暂存没写错；
- `[ksg]` 里 blk=320（v 段）的 group_acc 出现 1e35/inf，blk=0 永远正常；
- 把整个 tile 都暂存（死列 zfill 0）后，同一内核的输出回到正常量级。

修复：`stage_x` 每次暂存整个 tile，超出活跃范围的列用 `cp_async_zfill` 填 0。
引用该头的 11 个 TU 全部重编（脚本 build/_many2.bat）。

效果（build/infer_mini_nordc.exe = 193,829,376 B）：
- dflash2（tasks_cp8km, ctx 16384, --draft-tokens 3）：修前垃圾 → 修后 **7F3K9Q** ✅（prefill 591 / decode 12.6）
- MTP 12K dw2：52.10 → **55.43** t/s
- 六臂回归全过：cp8km 7F3K9Q 947.3/35.19、long 32K 746.0/31.01、cp64km 7F3K9Q 633.8/28.75、
  t3kL dw2 860.9/75.64、cp32kL dw2 801.3/61.05

已知代价：dw2 两条臂比修前低 4-6%（79.15→75.64、64.95→61.05），原因是死列在每 5 个 group
里都重复 zfill。下一步优化：改为每次 launch 一次的预清零（死列之后不再被覆盖）即可拿回。
