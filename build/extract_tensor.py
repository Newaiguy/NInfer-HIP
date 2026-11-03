import struct,sys
p=r"E:\\ninfer-models\\Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp.gguf"
name=sys.argv[1]; outp=sys.argv[2]
f=open(p,'rb'); f.read(4); struct.unpack('<I',f.read(4))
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
align=32
for _ in range(nkv):
    kk=rs(); t=struct.unpack('<I',f.read(4))[0]; v=rv(t)
    if kk=='general.alignment' and t==4: align=struct.unpack('<I',v)[0]
tens=[]
for _ in range(nt):
    nm=rs(); nd=struct.unpack('<I',f.read(4))[0]
    dims=[struct.unpack('<Q',f.read(8))[0] for _ in range(nd)]
    ty=struct.unpack('<I',f.read(4))[0]; off=struct.unpack('<Q',f.read(8))[0]
    tens.append((nm,dims,ty,off))
pos=f.tell()
data_start=(pos+align-1)//align*align
hit=[t for t in tens if t[0]==name]
if not hit: print("NOT FOUND"); sys.exit(1)
nm,dims,ty,off=hit[0]
ts=sorted(tens,key=lambda x:x[3]); i=[x[0] for x in ts].index(name)
nxt=ts[i+1][3] if i+1<len(ts) else None
size=(nxt-off) if nxt is not None else None
if size is None:
    # last tensor: infer from file size
    import os
    size=os.path.getsize(p)-data_start-off
f.seek(data_start+off)
data=f.read(size)
open(outp,'wb').write(data)
rows=dims[1] if len(dims)>1 else 1
print("name=%s type=%d dims=%s bytes=%d row_bytes=%d" % (nm,ty,dims,len(data),len(data)//rows))
