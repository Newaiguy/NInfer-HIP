import io
p = r'D:\ninfer-hip-migrate\releases\ninfer-hip-0.1.0-pre-r5\VERSION.txt'
t = io.open(p, encoding='utf-8').read()
t = t.replace('NInfer-HIP 0.1.0-pre-r4', 'NInfer-HIP 0.1.0-pre-r5')
t = t.replace('releases/tag/v0.1.0-pre-r4', 'releases/tag/v0.1.0-pre-r5')
t = t.replace('预发布（prerelease v0.1.0-pre-r4，已发布）', '候发布（prerelease v0.1.0-pre-r5，未发布；prefill 追平 llama 后发布）')
t = t.replace('构建时间    : 2026-10-31', '构建时间    : 2026-11-01')
t = t.replace('  size      : 193,544,704 B', '  size      : 193,540,096 B')
t = t.replace('  sha256    : CCF6B58CDF0E23598941B145FB11293039D951E5BF97ADEF278882978C288E6F', '  sha256    : 47FC171961BBA3295185E087A94D947228B76246A976794F696CCBEFB7F594C4')
lines = t.split('\n')
i = next(k for k, L in enumerate(lines) if L.startswith('  decode AR'))
j = next(k for k, L in enumerate(lines) if L.startswith('  正确性'))
new = [
  '  decode AR      : 37.5 @29tok(ctx2K) · 35.7 @5.8K(ctx16K) · 31.6 @31K(ctx32K)',
  '                   30.2 @48K(ctx49K) · 30.4 @48K(ctx64K) · 28.0 @65K(ctx66K)',
  '                   24.7 @98K(ctx96K) · **23.1 @126K(ctx131072)**',
  '  decode MTP dw2 : 79.2 @2.8K(ctx8K)（AR 36.2 → 2.19x） · 64.9 @24K(ctx49K)',
  '  prefill        : 861 @5.8K · 663 @31K · 556 @48K · 553 @48K(ctx64K)',
  '                   479 @65K(ctx66K) · 377 @98K(ctx96K) · **318 @126K(ctx131072)**',
  '  正确性         : needle 全命中 —— 5.8K 7F3K9Q · 48K 7F3K9Q · 64K 7F3K9Q · 126K K8M2Q9',
  '                   （126K = tasks_true128k 126,306 token）；2.8K/31K/98K 文本通顺',
]
lines[i:j+2] = new
t = '\n'.join(lines)
t = t.replace('  prefill: 我们 438 vs 752 @65K · 295 vs 575 @126K（0.5-0.6x，下一版主目标）',
              '  prefill: 我们 479 vs 752 @65K（0.64x）· 318 vs 575 @126K（0.55x）—— 仍是主差距')
t = t.replace('本版（相对 pre-r2）', 'pre-r4 版（相对 pre-r2）')
add = '''本版（pre-r5，相对 pre-r4）
  1 prefill attention 的 int4 K 反量化：每 CTA 每 ki 只做一次并落 smem（双缓冲 4 KiB），
    QK 的 B 片段从「4 路 warp 各自 4B code + 2B scale 全局散读」改成一条 16B LDS。
    数值逐位不变（32K 输出与改前逐 token 一致、126K needle 仍 K8M2Q9）。
    收益：32K 610 -> 663 (+8.7%)、48K 505 -> 556、64K 442/505 -> 479/553、96K 346 -> 377、
          126K 294 -> 318；128K 抬得最多（该档 KV 已落系统内存，原 4 路冗余读全压在 PCIe 上）。
  2 全量回归 10 臂通过（8K / 中文 / 32K / 48K / 64K / 65K / 98K / 126K / MTP 2.8K / MTP 24K），
    正确性 4 处 needle 全中，decode 与 pre-r4 持平（该路径走 SIMT 内核，不经本次改动的 kernel）。
  3 回滚点：prompt_bf16_wmma.cuh.bak_kstage_20261105、prompt.cu.bak_kstage_20261105。

'''
t = t.replace('未修（见 docs/PATCHLIST.md 末节）', add + '未修（见 docs/PATCHLIST.md 末节）')
t = t.replace('  prefill >=64K 落后 llama', '  prefill >=64K 落后 llama（65K 0.64x / 126K 0.55x）')
io.open(p, 'w', encoding='utf-8').write(t)
print('OK', len(t))