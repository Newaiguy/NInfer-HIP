import io, struct, os
for n in range(4):
    fa = 'build/_pda_%d.bin' % n; fb = 'build/_pdb_%d.bin' % n
    if not (os.path.exists(fa) and os.path.exists(fb)):
        continue
    A = io.open(fa, 'rb').read(); B = io.open(fb, 'rb').read()
    print('=== pair', n, 'size', len(A), len(B))
    tot = len(A) - (2*(1<<20) + 2*65536)
    nstat = (tot // 4) // 258
    off_acc = 2*nstat*4
    na = nstat*256
    o1 = off_acc + na*4
    o2 = o1 + (1<<20); o3 = o2 + (1<<20); o4 = o3 + 65536
    aa = A[off_acc:o1]; ab = B[off_acc:o1]
    va = A[o1:o2]; vb = B[o1:o2]
    ka = A[o2:o3]; kb = B[o2:o3]
    vsa = A[o3:o4]; vsb = B[o3:o4]
    ksa = A[o4:]; ksb = B[o4:]
    def nd(x, y): return sum(1 for p, q in zip(x, y) if p != q)
    print('  acc bytes diff', nd(aa, ab), 'of', len(aa))
    print('  V  code plane diff', nd(va, vb), 'of', len(va))
    print('  K  code plane diff', nd(ka, kb), 'of', len(ka))
    print('  V  scale plane diff', nd(vsa, vsb), 'of', len(vsa))
    print('  K  scale plane diff', nd(ksa, ksb), 'of', len(ksa))
