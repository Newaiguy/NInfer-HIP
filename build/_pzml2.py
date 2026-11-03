import io, struct, os
for n in range(4):
    fa = 'build/_pza_%d.bin' % n; fb = 'build/_pzb_%d.bin' % n
    if not (os.path.exists(fa) and os.path.exists(fb)):
        continue
    nstat = 24 * 32          # real stat slots; the +8 tail belongs to acc, not m/l
    hdr = 2 * nstat * 4
    A = io.open(fa, 'rb').read(hdr)
    B = io.open(fb, 'rb').read(hdr)
    MA = struct.unpack('<%df' % nstat, A[:nstat * 4]); LA = struct.unpack('<%df' % nstat, A[nstat * 4:hdr])
    MB = struct.unpack('<%df' % nstat, B[:nstat * 4]); LB = struct.unpack('<%df' % nstat, B[nstat * 4:hdr])
    md = sum(1 for i in range(nstat) if MA[i] != MB[i])
    ld = sum(1 for i in range(nstat) if LA[i] != LB[i])
    act = [i for i in range(nstat) if LA[i] > 0]
    ad = sum(1 for i in act if LA[i] != LB[i])
    print('pair', n, 'Mdiff', md, 'Ldiff', ld, 'active', len(act), 'activeLdiff', ad)
