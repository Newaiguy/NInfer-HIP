import io, struct, os
def nd(x, y): return sum(1 for p, q in zip(x, y) if p != q)
for n in range(4):
    pd_a = 'build/_pda_%d.bin' % n; pd_b = 'build/_pdb_%d.bin' % n
    pq_a = 'build/_pqa_%d.bin' % n; pq_b = 'build/_pqb_%d.bin' % n
    if not all(os.path.exists(f) for f in (pd_a, pd_b, pq_a, pq_b)):
        print(n, 'missing'); continue
    A = io.open(pd_a, 'rb').read(); B = io.open(pd_b, 'rb').read()
    tot = len(A) - (2*(1<<20) + 2*65536)
    nstat = (tot // 4) // 258
    accoff = 2*nstat*4; accend = accoff + nstat*256*4
    accA = A[accoff:accend]; accB = B[accoff:accend]
    QA = io.open(pq_a, 'rb').read(); QB = io.open(pq_b, 'rb').read()
    print('== pair', n, 'nstat', nstat, 'lenQA', len(QA))
    print('   pre-reduce  A vs B :', nd(accA, accB))
    print('   post-reduce A vs B :', nd(QA, QB))
    print('   A pre vs A post    :', nd(accA, QA))
    print('   B pre vs B post    :', nd(accB, QB))
