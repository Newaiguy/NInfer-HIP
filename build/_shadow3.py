import io, struct, os
nslot = 24 * 40
def load(f):
    A = io.open(f, 'rb').read()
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
    canon = [(h, s) for h in range(24) for s in range(9) if slot(A, h, s) != slot(B, h, s)]
    shad = [(h, s) for h in range(24) for s in range(9) if slot(A, h, s + 32) != slot(B, h, s + 32)]
    sameA = sum(1 for h in range(24) for s in range(9) if slot(A, h, s) != slot(A, h, s + 32))
    print('pair', n, '| canon differ', len(canon), '/216 | tail-shadow differ', len(shad), '/216 | A canon!=tail', sameA)
