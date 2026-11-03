import io, struct, os
for n in range(4):
    fa = 'build/_pda_%d.bin' % n; fb = 'build/_pdb_%d.bin' % n
    if not (os.path.exists(fa) and os.path.exists(fb)):
        continue
    A = io.open(fa, 'rb').read(); B = io.open(fb, 'rb').read()
    tot = len(A)//4; nstat = tot//258
    ma = struct.unpack('<%df' % nstat, A[:nstat*4])
    la = struct.unpack('<%df' % nstat, A[nstat*4:2*nstat*4])
    oa = 2*nstat*4; na = nstat*256
    aa = struct.unpack('<%df' % na, A[oa:oa+na*4]); ab = struct.unpack('<%df' % na, B[oa:oa+na*4])
    print('=== pair', n)
    act = 0; actdiff = 0; nact = 0; ndiff = 0
    per_head = {}
    for h in range(24):
        for s in range(32):
            sl = h + 24*s
            base = sl*256
            same = aa[base:base+256] == ab[base:base+256]
            isact = la[sl] > 0
            if isact:
                nact += 1
                if not same: actdiff += 1
            else:
                if not same: ndiff += 1
            per_head.setdefault(h, []).append((s, isact, same))
    print('  active slots', nact, 'of', nstat, ' active-diff', actdiff, ' neutral-diff', ndiff)
    for h in [0,1,10,11]:
        act_splits = [s for s,a,sm in per_head[h] if a]
        bad = [s for s,a,sm in per_head[h] if a and not sm]
        print('   head', h, 'active splits', act_splits, 'diff', bad)
