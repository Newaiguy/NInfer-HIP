import struct, sys, array
M=960; L=960; A=960*256
def load(fn):
    d=open(fn,'rb').read()
    off=0
    m=array.array('f'); m.frombytes(d[off:off+M*4]); off+=M*4
    l=array.array('f'); l.frombytes(d[off:off+L*4]); off+=L*4
    a=array.array('f'); a.frombytes(d[off:off+A*4]); off+=A*4
    return d,m,l,a,off
fa,fb=sys.argv[1],sys.argv[2]
da,ma,la,aa,offa=load(fa)
db,mb,lb,ab,offb=load(fb)
def cnt(x,y):
    n=0; mx=0.0
    for u,v in zip(x,y):
        if struct.pack('<f',u)!=struct.pack('<f',v):
            n+=1; mx=max(mx,abs(u-v))
    return n,mx
print("file A",fa,"B",fb)
print("total", len(da), len(db))
nm,mxm=cnt(ma,mb); nl,mxl=cnt(la,lb)
print("m diffs",nm,"max",mxm," l diffs",nl,"max",mxl)
# per-slab acc diffs over the ACTIVE region 0..215 plus witness slabs
def slabdiff(a,b,s):
    base=s*256
    return cnt(a[base:base+256], b[base:base+256])
bad=[]
for s in range(0,216):
    n,mx=slabdiff(aa,ab,s)
    if n: bad.append((s,n,mx))
print("active slabs with diffs:",len(bad),"of 216; total floats",sum(x[1] for x in bad))
print("first 12:",[(s,n,round(mx,4)) for s,n,mx in bad[:12]])
# witness slabs 768..771 indexed by cta = bx*32+split
for s,name in ((768,'V sum (fv_v)'),(769,'K sum (fv_k)'),(770,'p sum (r0)'),(771,'page sum')):
    base=s*256
    n,mx=slabdiff(aa,ab,s)
    print("--- witness slab %d %s: ndiff=%d max=%.6g"%(s,name,n,mx))
    for bx in range(0,2):
        print("   bx=%d A:"%bx, " ".join("%d:%.6g"%(k,aa[base+bx*32+k]) for k in range(0,10)))
        print("   bx=%d B:"%bx, " ".join("%d:%.6g"%(k,ab[base+bx*32+k]) for k in range(0,10)))
# o witness: head0 split0 full 256 dims (slab 772) and head1 (773)
for s,name in ((772,'o head0 split0'),(773,'o head1 split0')):
    base=s*256
    n,mx=slabdiff(aa,ab,s)
    print("--- %s witness slab %d: ndiff=%d max=%.6g"%(name,s,n,mx))
    print("   A[0:8]",[round(aa[base+k],6) for k in range(8)])
    print("   B[0:8]",[round(ab[base+k],6) for k in range(8)])
    print("   sumA=%.6g sumB=%.6g"%(sum(aa[base:base+256]),sum(ab[base:base+256])))
# block table pages
tb=offa+A*4+12*1024*1024*2+2*1024*1024*2
if tb+1024<=len(da):
    tab=struct.unpack('<256i', da[tb:tb+1024])
    print("block_table[0:8]",tab[:8])
else:
    print("block_table offset out of range", tb, len(da))
