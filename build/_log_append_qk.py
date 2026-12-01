import io
p='D:/ninfer-hip-migrate/OPTIMIZATION-LOG.md'
before=len(open(p,'rb').read())
txt = """
## 2026-12-01 rk8v4 预填 QK 段：hoist 采纳，staging 与配对读否决（条件化结论）
- 预算（编译期探针，32K tasks_ab_32k.txt prompt=32873，rk8v4 + MTP d2）：跳整段 QK 918.3/917.7 vs 基线 788.1/779.3 t/s ⇒ QK 循环 ≈5.9 ms（总时 41.7 ms 的 14%）；再把 K 码 8B 全局读替换成常量（保留 mma 与地址数学）得 878.7/877.4 ⇒ K 码读 ≈4.2 ms，占 QK 循环 70%。
- 采纳（prompt_bf16_wmma.cuh 的 KInt8 直算分支）：每 tile 把 K 的 block_table 探测/物理页/行基址 hoist 出 ki 循环（krow[QKNt]、k_page[QKNt]，探测 64 次/tile → 4 次），K 码两次 4B 读合成一次 8B uint2 读。实测 32K 779.2–789.1 vs 对照 775.4–777.6（+1.2%），94K 481.5 vs 476.2（+1.1%），8K 976/961 vs 975/963（持平），decode 全部持平，8K/32K/94K token 与参照逐位一致。
- 否决 A：ksf 每 G64 组缓存一次 + #pragma unroll 4 —— 32K 774.7/765.9，比采纳版更慢（多出寄存器与发射压力，L1 已能命中）。
- 否决 B：K tile staging（把 64×256B 原始 int8 K 码先搬进 Vt 区 16 KiB、16B bucket (d0>>4)^(key&7) swizzle、QK 改 8B LDS 读、QK 后 V staging 覆盖）—— 32K 730.3（−6%）、8K 960.4；多一趟 16 KB 拷贝 + 额外 syncthreads 抵不过省下的分散读，整段已回退。
- 否决 C：ki 配对 16B 读（ki/ki+1 合成 32 维窗口，lane<16 读 [ki*16,+16)、lane>=16 读 [+16,+16) 使 16 键×32 维=512B 占满 16 个 32B sector，另一半用 __shfl_xor_sync 交换）：编译通过，运行 8K 预填即 hipErrorLaunchFailure（device.cu:132 cudaStreamSynchronize）。未定位（不能排除该 kernel 内 full-mask shuffle 或寄存器压力）。因该 kernel 历史上一次 launch failure 曾导致整机重启，停止在该段继续实验，源码已回退到采纳版。
- 结论条件：gfx1201 / rk8v4 / prompt_bf16_wmma.cuh / Bc=64 / QKKs=16；换 K 缓存布局或 K 维度需重测。
- 环境：配对读崩溃（hipErrorLaunchFailure）之后，本机 GPU 上下文进入异常状态——此后连未改动的对照二进制 build/infer_mini_restore.exe 在 8K/32K 预填（[prompt-meta] 之后）也挂死，13 token 的小请求仍正常。判定为驱动/上下文需要重启恢复，不能据此把它当源码回归。
- 教训（磁盘）：D: 剩余 <1 GB 时 llvm-ar rcs 会静默写出截断库（llvm-ar t 在 serve_anthropic_messages_response.cpp.obj 处报 truncated or malformed archive，只列出 427/462 成员），随后链接报 clang: error: linker command failed due to signal。修复：build/_repair_lib2.py 用 build_nordc 的 .o/.obj 按 ninfer_hip.lib.before_minblocks1.bak 的成员名分 40 个一批 ar rcs 重建。每个实验 exe 约 220 MB，用完即删。
"""
with open(p,'ab') as f: f.write(txt.encode('utf-8'))
print('LOG',before,'->',len(open(p,'rb').read()))
