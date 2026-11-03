import struct, collections, sys, json
p = r"E:\\ninfer-models\\Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp.gguf"
f = open(p,'rb'); f.read(4); ver=struct.unpack('<I',f.read(4))[0]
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
ts=sorted(tens,key=lambda x:x[3])
rows_out=[]
for i,(nm,dims,ty,off) in enumerate(ts):
    if i+1>=len(ts): continue
    sz=ts[i+1][3]-off
    k = dims[0]
    rows = dims[1] if len(dims)>1 else 1
    rows_out.append(dict(name=nm, type=TYPES.get(ty,str(ty)), k=k, rows=rows,
                         rowbytes=sz//rows if rows else 0, bytes=sz, nd=len(dims), dims=dims))
json.dump(rows_out, open(r"D:\ninfer-hip-migrate\build\gguf_dir.json","w"))
# aggregate by suffix (blk.N.<suffix>)
def suffix(n):
    parts=n.split('.')
    return parts[2] if len(parts)>2 and parts[0]=='blk' else n
agg=collections.defaultdict(lambda: [0,0,collections.Counter()])
for t in rows_out:
    if t['name'].startswith('blk.') and t['name'].split('.')[1] in ('64',): continue
    s=suffix(t['name'])
    agg[s][0]+=t['bytes']; agg[s][1]+=1; agg[s][2][t['type']]+=1
print("=== bytes by tensor suffix (layer 0-63 only) ===")
tot=0
for s,(b,c,ty) in sorted(agg.items(), key=lambda x:-x[1][0]):
    tot+=b
    print("%-22s %9.2f MB  n=%3d  types=%s" % (s, b/1e6, c, dict(ty)))
print("TOTAL %.2f MB" % (tot/1e6))
print()
print("=== per-suffix k / rows (first layer of each kind) ===")
seen=set()
for t in rows_out:
    s=suffix(t['name'])
    if s in seen: continue
    seen.add(s)
    print("%-22s %-8s k=%-6d rows=%-6d rb=%-6d bytes=%.2fMB dims=%s" % (s,t['type'],t['k'],t['rows'],t['rowbytes'],t['bytes']/1e6,t['dims']))
