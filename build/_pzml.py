import io, struct, os
nslot = 24 * 40
for n in range(4):
    fa = 'build/_pza_%d.bin' % n; fb = 'build/_pzb_%d.bin' % n
    if not (os.path.exists(fa) and os.path.exists(fb)):
        continue
    hdr = 2 * nslot * 4
    A = io.open(fa, 'rb').read(hdr)
    B = io.open(fb, 'rb').read(hdr)
    MA = struct.unpack('<%df' % nslot, A[:nslot * 4])
    LA = struct.unpack('<%df' % nslot, A[nslot * 4:hdr])
    MB = struct.unpack('<%df' % nslot, B[:nslot * 4])
    LB = struct.unpack('<%df' % nslot, B[nslot * 4:hdr])
    md = sum(1 for i in range(nslot) if MA[i] != MB[i])
    ld = sum(1 for i in range(nslot) if LA[i] != LB[i])
    act = sum(1 for i in range(nslot) if LA[i] > 0)
    print('pair', n, 'active', act, 'Mdiff', md, 'Ldiff', ld)
