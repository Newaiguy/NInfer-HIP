import io, struct, os
KC = 12 << 20
nstat = 24 * 40
for n in range(4):
    fa = 'build/_pza_%d.bin' % n; fb = 'build/_pzb_%d.bin' % n
    if not (os.path.exists(fa) and os.path.exists(fb)):
        continue
    A = io.open(fa, 'rb').read(); B = io.open(fb, 'rb').read()
    off = 2 * nstat * 4 + nstat * 256 * 4 + 2 * KC + 2 * (1 << 21) + 256
    qa = A[off:]; qb = B[off:]
    d = sum(1 for x, y in zip(qa, qb) if x != y)
    print('pair', n, 'q bytes', len(qa), 'q diff bytes', d)
    if d:
        for i in range(0, min(len(qa), 64), 2):
            av = struct.unpack('<f', b'\x00\x00' + qa[i:i + 2])[0]
            bv = struct.unpack('<f', b'\x00\x00' + qb[i:i + 2])[0]
            if qa[i:i + 2] != qb[i:i + 2]:
                print('   elem', i // 2, av, bv)
                break
