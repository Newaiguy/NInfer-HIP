import io, struct, os
for n in range(4):
    fa = 'build/_pza_%d.bin' % n; fb = 'build/_pzb_%d.bin' % n
    if not (os.path.exists(fa) and os.path.exists(fb)):
        print(n, 'missing'); continue
    A = io.open(fa, 'rb').read(); B = io.open(fb, 'rb').read()
    nslot = 24 * 40
    accOff = 2 * nslot * 4
    accA = struct.unpack('<%df' % (nslot * 256), A[accOff:accOff + nslot * 256 * 4])
    accB = struct.unpack('<%df' % (nslot * 256), B[accOff:accOff + nslot * 256 * 4])
    def slot(acc, h, s):
        return acc[(h + 24 * s) * 256:(h + 24 * s) * 256 + 256]
    canon = 0; shad = 0; xrun = 0; xnrun = 0
    for h in range(24):
        for s in range(32):
            a = slot(accA, h, s); b = slot(accB, h, s)
            sa = slot(accA, h, s + 8); sb = slot(accB, h, s + 8)
            if a != b: canon += 1
            if sa != sb: shad += 1
            if a != sa: xrun += 1
            if b != sb: xnrun += 1
    print('pair', n, '| canon differ', canon, '/768 | shadow differ', shad, '/768 | canon!=shadow A', xrun, 'B', xnrun)
