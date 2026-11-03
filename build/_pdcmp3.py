import io, struct, os
A = io.open('build/_pda_0.bin','rb').read(); B = io.open('build/_pdb_0.bin','rb').read()
tot = len(A)//4; nstat = tot//258
ma = struct.unpack('<%df' % nstat, A[:nstat*4]); la = struct.unpack('<%df' % nstat, A[nstat*4:2*nstat*4])
lb = struct.unpack('<%df' % nstat, B[nstat*4:2*nstat*4])
oa = 2*nstat*4; na = nstat*256
aa = struct.unpack('<%df' % na, A[oa:oa+na*4]); ab = struct.unpack('<%df' % na, B[oa:oa+na*4])
for (h, s) in [(0,1),(0,3),(10,0),(10,5)]:
    sl = h + 24*s; base = sl*256
    x = aa[base:base+256]; y = ab[base:base+256]
    print('head',h,'split',s,'l=%.6f/%.6f' % (la[sl], lb[sl]))
    print('   A[0:6]', ['%.6f' % v for v in x[:6]])
    print('   B[0:6]', ['%.6f' % v for v in y[:6]])
    ratios = [ (p/q) if q != 0 else float('nan') for p,q in zip(x,y)]
    rr = [r for r in ratios if r==r and abs(r)<1e6]
    print('   ratio mean %.6f min %.6f max %.6f' % (sum(rr)/len(rr), min(rr), max(rr)) if rr else '   no ratio')
    dd = [abs(p-q) for p,q in zip(x,y)]
    print('   max|d| %.6g  mean|d| %.6g  max|x| %.6g' % (max(dd), sum(dd)/len(dd), max(abs(v) for v in x)))
    # where do they differ (d indices)
    di = [i for i,(p,q) in enumerate(zip(x,y)) if p!=q]
    print('   diff d count', len(di), 'first', di[:8], 'last', di[-4:])
