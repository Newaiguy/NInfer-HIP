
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
kv={}
for _ in range(nkv):
    k=rs(); t=struct.unpack('<I',f.read(4))[0]; kv[k]=rv(t)
TYPES={0:'F32',1:'F16',2:'Q4_0',3:'Q4_1',6:'Q5_0',7:'Q5_1',8:'Q8_0',9:'Q8_1',10:'Q2_K',11:'Q3_K',12:'Q4_K',13:'Q5_K',14:'Q6_K',15:'Q8_K',16:'IQ2_XXS',17:'IQ2_XS',18:'IQ3_XXS',19:'IQ1_S',20:'IQ4_NL',21:'IQ3_S',22:'IQ2_S',23:'IQ4_XS',24:'I8',25:'I16',26:'I32',27:'I64',28:'F64',29:'IQ1_M',30:'BF16'}
tens=[]
for _ in range(nt):
    nm=rs(); nd=struct.unpack('<I',f.read(4))[0]
    dims=[struct.unpack('<Q',f.read(8))[0] for _ in range(nd)]
    ty=struct.unpack('<I',f.read(4))[0]; off=struct.unpack('<Q',f.read(8))[0]
    tens.append((nm,dims,ty,off))
import math
# compute sizes via next offset ordering
tens_sorted=sorted(tens,key=lambda x:x[3])
data_start=None
hist=collections.Counter()
for i,(nm,dims,ty,off) in enumerate(tens_sorted):
    nxt = tens_sorted[i+1][3] if i+1<len(tens_sorted) else None
    sz = (nxt-off) if nxt else None
    hist[TYPES.get(ty,str(ty))]+=1
    if sz: hist[TYPES.get(ty,str(ty))+"_MB"]+=0
print("type histogram:",dict((k,v) for k,v in hist.items() if not k.endswith('_MB')))
big=sorted([t for t in tens_sorted if (tens_sorted.index(t)+1)<len(tens_sorted)],key=lambda x:-(tens_sorted[tens_sorted.index(x)+1][3]-x[3]))[:8]
def numel(dims):
    n=1
    for d in dims: n*=d
    return n
for nm,dims,ty,off in big:
    i=tens_sorted.index((nm,dims,ty,off))
    nxt=tens_sorted[i+1][3]
    sz=nxt-off
    n=numel(dims)
    rows=dims[1] if len(dims)>1 else 1
    print("%-40s %-8s dims=%s bytes=%d rowbytes=%d" % (nm,TYPES.get(ty,ty),dims,sz,sz//rows))
print("data_offset_guess:", min(t[3] for t in tens))
print("align:", kv.get('general.alignment'))
