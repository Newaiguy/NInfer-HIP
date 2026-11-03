import io, struct, os
def load(f):
    A = io.open(f, 'rb').read()
    nslot = 24 * 40
    off = 2 * nslot * 4
    return struct.unpack('<%df' % (nslot * 256), A[off:off + nslot * 256 * 4])
def slot(acc, h, s):
    i = (h + 24 * s) * 256
    return acc[i:i + 256]
for n in range(4):
    fa = 'build/_pza_%d.bin' % n; fb = 'build/_pzb_%d.bin' % n
    if not (os.path.exists(fa) and os.path.exists(fb)):
        continue
    A = load(fa); B = load(fb)
    print('== pair', n)
    canon = sorted({(h, s) for h in range(24) for s in range(32) if slot(A, h, s) != slot(B, h, s)})
    shad = sorted({(h, s - 8) for h in range(24) for s in range(32, 40) if slot(A, h, s) != slot(B, h, s)})
    print('  canon differ', len(canon), 'splits', sorted({s for h, s in canon}))
    print('  shadow differ', len(shad), 'splits', sorted({s for h, s in shad}))
    # does canonical(s) equal the shadow copy of s (slot s+8) inside the same run?
    same_A = sum(1 for h in range(24) for s in range(24) if slot(A, h, s) == slot(A, h, s + 8))
    print('  A: canon(s)==shadow(s) for s<24:', same_A, '/', 24 * 24)
