import sys, os, hashlib, struct
d = sys.argv[1] if len(sys.argv)>1 else 'D:/ninfer-hip-migrate/build/_pdx'
SPL = int(sys.argv[2]) if len(sys.argv)>2 else 32
def load(p):
    return open(p,'rb').read() if os.path.exists(p) else None
nstat = 24*(SPL+8)
off_m=0; sz_m=nstat*4
off_l=sz_m; sz_l=nstat*4
off_a=sz_m+sz_l; sz_a=nstat*256*4
off_v=off_a+sz_a; sz_v=12<<20
off_k=off_v+sz_v; sz_k=12<<20
off_vs=off_k+sz_k; sz_vs=2<<20
off_ks=off_vs+sz_vs; sz_ks=2<<20
off_tab=off_ks+sz_ks
SEC=[('M',off_m,off_l),('L',off_l,off_a),('ACC',off_a,off_v),('V',off_v,off_k),('K',off_k,off_vs),('VS',off_vs,off_ks),('KS',off_ks,off_tab)]
def which(o):
    for nm,s,e in SEC:
        if s<=o<e: return nm
    return 'TAIL'
for nm in ['A','B','C']:
    p=os.path.join(d,nm,'_pd_0.bin'); b=load(p)
    if b is None: print(nm,'MISSING'); continue
    print(nm,'size',len(b),'sha',hashlib.sha256(b).hexdigest()[:16])
A=load(os.path.join(d,'A','_pd_0.bin')); B=load(os.path.join(d,'B','_pd_0.bin'))
if not(A and B): sys.exit(0)
n=min(len(A),len(B))
diff=[i for i in range(n) if A[i]!=B[i]]
print('ndiff_bytes',len(diff),'first',(diff[0] if diff else None),'section_of_first',(which(diff[0]) if diff else '-'))
if diff:
    from collections import Counter
    print('  sections',dict(Counter(which(i) for i in diff)))
fa=struct.unpack_from('<%df'%nstat,A,0); fb=struct.unpack_from('<%df'%nstat,B,0)
print('M identical',fa==fb,'sumA %.9g'%sum(fa),'sumB %.9g'%sum(fb))
la=struct.unpack_from('<%df'%nstat,A,off_l); lb=struct.unpack_from('<%df'%nstat,B,off_l)
print('L identical',la==lb,'sumA %.9g'%sum(la),'sumB %.9g'%sum(lb))
na=nstat*256
aa=struct.unpack_from('<%df'%na,A,off_a); ab=struct.unpack_from('<%df'%na,B,off_a)
dd=[(i,x,y) for i,(x,y) in enumerate(zip(aa,ab)) if x!=y]
print('ACC ndiff',len(dd),'/',na,'maxabs',(max(abs(x-y) for _,x,y in dd) if dd else 0))
if dd:
    from collections import Counter
    print('  first3',[(i,x,y) for i,x,y in dd[:3]])
    print('  by head',dict(sorted(Counter(i//256 for i,_,_ in dd).items())))
    print('  by split',dict(sorted(Counter(i%256//1 for i,_,_ in dd).items())[:5]) if False else '')
print('V identical',A[off_v:off_k]==B[off_v:off_k])
print('K identical',A[off_k:off_vs]==B[off_k:off_vs])
print('VS identical',A[off_vs:off_ks]==B[off_vs:off_ks])
print('KS identical',A[off_ks:off_tab]==B[off_ks:off_tab])
print('TAIL(tab/pos/q) identical',A[off_tab:]==B[off_tab:],'size',len(A)-off_tab)
