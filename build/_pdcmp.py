import io, struct, os
from collections import Counter
for n in range(4):
    fa = 'build/_pda_%d.bin' % n; fb = 'build/_pdb_%d.bin' % n
    if not (os.path.exists(fa) and os.path.exists(fb)):
        print(n, 'missing'); continue
    A = io.open(fa, 'rb').read(); B = io.open(fb, 'rb').read()
    tot = len(A) // 4
    nstat = tot // 258
    assert nstat * 258 == tot, (tot, nstat)
    ma = struct.unpack('<%df' % nstat, A[:nstat*4]); mb = struct.unpack('<%df' % nstat, B[:nstat*4])
    la = struct.unpack('<%df' % nstat, A[nstat*4:2*nstat*4]); lb = struct.unpack('<%df' % nstat, B[nstat*4:2*nstat*4])
    oa = 2*nstat*4
    na = nstat*256
    aa = struct.unpack('<%df' % na, A[oa:oa+na*4]); ab = struct.unpack('<%df' % na, B[oa:oa+na*4])
    def nd(x, y): return sum(1 for p, q in zip(x, y) if p != q and not (p != p and q != q))
    dm, dl, da = nd(ma, mb), nd(la, lb), nd(aa, ab)
    print('=== pair', n, 'nstat', nstat, 'diff m', dm, 'l', dl, 'acc', da, '/', na)
    if da:
        c = Counter(i // 256 for i, (x, y) in enumerate(zip(aa, ab)) if x != y and not (x != x and y != y))
        print('   acc diff by head', dict(sorted(c.items())))
        c2 = Counter(i % 256 for i, (x, y) in enumerate(zip(aa, ab)) if x != y and not (x != x and y != y))
        print('   acc diff by d(first12)', sorted(c2.items())[:12], 'distinct d', len(c2))
