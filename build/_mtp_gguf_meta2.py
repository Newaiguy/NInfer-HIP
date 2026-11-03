
import struct
p = r"E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp.gguf"
f = open(p,'rb')
f.read(4); struct.unpack('<I', f.read(4))[0]
n_tensors, n_kv = struct.unpack('<QQ', f.read(16))
def rd_str(f):
    n = struct.unpack('<Q', f.read(8))[0]
    return f.read(n).decode('utf-8','replace')
def rd_val(f,t):
    import struct as s
    if t==0: return s.unpack('<B',f.read(1))[0]
    if t==1: return s.unpack('<b',f.read(1))[0]
    if t==2: return s.unpack('<H',f.read(2))[0]
    if t==3: return s.unpack('<h',f.read(2))[0]
    if t==4: return s.unpack('<I',f.read(4))[0]
    if t==5: return s.unpack('<i',f.read(4))[0]
    if t==6: return s.unpack('<f',f.read(4))[0]
    if t==7: return s.unpack('<B',f.read(1))[0]
    if t==8: return rd_str(f)
    if t==9:
        at=s.unpack('<I',f.read(4))[0]; n=s.unpack('<Q',f.read(8))[0]
        return [rd_val(f,at) for _ in range(n)]
    if t==10: return s.unpack('<Q',f.read(8))[0]
    if t==11: return s.unpack('<q',f.read(8))[0]
    if t==12: return s.unpack('<d',f.read(8))[0]
    raise ValueError(t)
kv={}
for _ in range(n_kv):
    k=rd_str(f); t=struct.unpack('<I',f.read(4))[0]; kv[k]=rd_val(f,t)
ts=[]
for _ in range(n_tensors):
    name=rd_str(f); nd=struct.unpack('<I',f.read(4))[0]
    dims=[struct.unpack('<Q',f.read(8))[0] for _ in range(nd)]
    tt=struct.unpack('<I',f.read(4))[0]; off=struct.unpack('<Q',f.read(8))[0]
    ts.append((name,dims,tt,off))
import re
others=[t for t in ts if not re.match(r'^blk\.\d+\.', t[0])]
print("non-blk tensors:", len(others))
for t in others: print(" ", t[0], t[1], "type", t[2])
blks=sorted({int(re.match(r'^blk\.(\d+)\.', t[0]).group(1)) for t in ts if re.match(r'^blk\.\d+\.', t[0])})
print("block indices:", blks[0], "..", blks[-1], "count", len(blks))
hi=[t for t in ts if re.match(r'^blk\.\d+\.', t[0]) and int(re.match(r'^blk\.(\d+)\.', t[0]).group(1)) > 63]
print("tensors with blk>63:", len(hi))
for t in hi: print(" ", t[0], t[1], "type", t[2])
print("--- kv keys ---")
for k in sorted(kv): 
    v = kv[k]
    if isinstance(v, list) and len(v) > 8: v = str(v[:8]) + "...len=%d" % len(v)
    print(" ", k, "=", v)
