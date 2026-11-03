
import struct,collections
p=r"E:\\ninfer-models\\Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp.gguf"
f=open(p,'rb'); f.read(4); ver=struct.unpack('<I',f.read(4))[0]
nt=struct.unpack('<Q',f.read(8))[0]; nkv=struct.unpack('<Q',f.read(8))[0]
def rs():
    n=struct.unpack('<Q',f.read(8))[0]; return f.read(n).decode('utf-8','replace')
def rv(t):
    if t in (0,1,7): return f.read(1)
    if t in (2,3): return f.read(2)
    if t in (4,5,6): return f.read(4)
    if t in (10,11,12): return f.read(8)
    if t==8: return rs()
    if t==9:
        at=struct.unpack('<I',f.read(4))[0]; n=struct.unpack('<Q',f.read(8))[0]
        for _ in range(n): rv(at)
        return None
    raise Exception(t)
for _ in range(nkv):
    k=rs(); t=struct.unpack('<I',f.read(4))[0]; rv(t)
tens=[]
for _ in range(nt):
    nm=rs(); nd=struct.unpack('<I',f.read(4))[0]
    dims=[struct.unpack('<Q',f.read(8))[0] for _ in range(nd)]
    ty=struct.unpack('<I',f.read(4))[0]; off=struct.unpack('<Q',f.read(8))[0]
    tens.append([nm,dims,ty,off])
TYPES={10:'Q2_K',11:'Q3_K',12:'Q4_K',14:'Q6_K',16:'IQ2_XXS',17:'IQ2_XS',18:'IQ3_XXS',21:'IQ3_S',22:'IQ2_S',23:'IQ4_XS',29:'IQ1_M',30:'BF16',0:'F32'}
ts=sorted(tens,key=lambda x:x[3])
for i,t in enumerate(ts):
    t.append(ts[i+1][3]-t[3] if i+1<len(ts) else None)
# representative IQ3_S of layer 0..3
for t in ts:
    nm,dims,ty,off,sz=t
    if TYPES.get(ty)=='IQ3_S' and nm.startswith('blk.0.') or (TYPES.get(ty)=='IQ3_S' and nm.startswith('blk.1.')):
        rows=dims[1] if len(dims)>1 else 1
        print("%-34s %-7s dims=%s bytes=%d rowbytes=%d" % (nm,TYPES[ty],dims,sz,sz//rows))
print('---- IQ3_S dim-shape groups ----')
g=collections.Counter()
for nm,dims,ty,off,sz in ts:
    if TYPES.get(ty)=='IQ3_S':
        g[tuple(dims)]+=1
for k,v in g.items(): print(k,'x',v)
print('---- all type x shape groups (top) ----')
g2=collections.Counter()
for nm,dims,ty,off,sz in ts:
    if not nm.startswith('blk.') or 1==1:
        g2[(TYPES.get(ty,ty),tuple(dims))]+=1
for k,v in sorted(g2.items(),key=lambda x:-x[1])[:18]: print(k,v)
