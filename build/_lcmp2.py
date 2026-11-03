
import struct, array, collections, math
def load(path):
    recs=[]; f=open(path,'rb')
    while True:
        h=f.read(72)
        if len(h)<72: break
        tag=h[:15].split(b'\x00')[0].decode()
        d,layer,t=struct.unpack('<iii',h[60:72])
        n=d*t; buf=f.read(n*2)
        if len(buf)<n*2: break
        recs.append((tag,layer,d,t,buf))
    return recs
A=load('D:/ninfer-hip-migrate/build/_LA.bin'); B=load('D:/ninfer-hip-migrate/build/_LB.bin')
def h2f(u): return struct.unpack('<f', struct.pack('<I', u<<16))[0]
for rec in (2,4):
    ta,la,d,t,ba=A[rec]; tb,lb,db,tb2,bb=B[rec]
    na=array.array('H'); na.frombytes(ba); nb=array.array('H'); nb.frombytes(bb)
    D=256; T=len(na)//D
    diffs=[j for j in range(len(na)) if na[j]!=nb[j]]
    heads=collections.Counter((j%D and (j//D)) for j in diffs)
    print('rec',rec,ta,'T',T,'ndiff',len(diffs))
    cols=collections.Counter(j//D for j in diffs)
    print('  diff column -> count:',dict(sorted(cols.items())))
    dims=sorted(set(j%D for j in diffs))
    print('  diff dims count',len(dims), dims[:20], '...' if len(dims)>20 else '')
    mx=0; worst=None
    for j in diffs:
        va=h2f(na[j]); vb=h2f(nb[j]); dd=abs(va-vb)
        if dd>mx: mx=dd; worst=(j,va,vb)
    print('  max abs diff', mx, 'at', worst)
    # also compare against a: rel
    print('  sample:', [(j, h2f(na[j]), h2f(nb[j])) for j in diffs[:6]])
