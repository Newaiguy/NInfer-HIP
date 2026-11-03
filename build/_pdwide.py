import io, os
KC = 12<<20
def nd(x, y): return sum(1 for p, q in zip(x, y) if p != q)
for n in range(4):
    fa = 'build/_pda_%d.bin' % n; fb = 'build/_pdb_%d.bin' % n
    if not (os.path.exists(fa) and os.path.exists(fb)):
        print(n, 'missing'); continue
    A = io.open(fa, 'rb').read(); B = io.open(fb, 'rb').read()
    nstat = 24 * 32
    accoff = 2*nstat*4; accend = accoff + nstat*256*4
    off = accend
    hvA = A[off:off+KC]; hvB = B[off:off+KC]; off += KC
    hkA = A[off:off+KC]; hkB = B[off:off+KC]; off += KC
    svA = A[off:off+(1<<21)]; svB = B[off:off+(1<<21)]; off += 1<<21
    skA = A[off:off+(1<<21)]; skB = B[off:off+(1<<21)]; off += 1<<21
    tab = A[off:]; tabB = B[off:]
    print('== pair', n, 'taplen', len(tab))
    print('   acc :', nd(A[accoff:accend], B[accoff:accend]))
    print('   Vcode:', nd(hvA, hvB), ' Kcode:', nd(hkA, hkB))
    print('   Vscale:', nd(svA, svB), ' Kscale:', nd(skA, skB))
    print('   table:', nd(tab, tabB))
