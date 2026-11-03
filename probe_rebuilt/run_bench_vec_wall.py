import struct,os,subprocess,sys
GGUF=r"E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp.gguf"
OUTD=r"D:\ninfer-hip-migrate\bench_bins"
os.makedirs(OUTD,exist_ok=True)
f=open(GGUF,'rb'); f.read(4); struct.unpack('<I',f.read(4))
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
    tens.append([nm,tuple(dims),ty,off])
pos=f.tell(); data_start=(pos+align-1)//align*align
ts=sorted(tens,key=lambda x:x[3])
for i,t in enumerate(ts):
    t.append(ts[i+1][3]-t[3] if i+1<len(ts) else os.path.getsize(GGUF)-data_start-t[3])

# representatives: prefer blk.0.* / blk.1.*
want=[(21,(5120,17408)),(21,(17408,5120)),(21,(6144,5120)),(21,(5120,10240)),
      (18,(5120,17408)),(23,(5120,17408)),(12,(5120,248320)),(22,(5120,248320)),(12,(17408,5120))]
EXE=r"D:\ninfer-hip-migrate\build_nordc\bench_vec_wall.exe"
res=[]
for ty,dims in want:
    cands=[t for t in ts if t[2]==ty and t[1]==dims]
    if not cands: print("no candidate",ty,dims); continue
    cands.sort(key=lambda t:(len(t[0]),t[0]))
    t=cands[0]
    nm,dims2,ty2,off,sz=t
    rows=dims2[1] if len(dims2)>1 else 1
    rb=sz//rows
    binp=os.path.join(OUTD,nm+".bin")
    if not os.path.exists(binp) or os.path.getsize(binp)!=sz:
        f.seek(data_start+off); d=f.read(sz); open(binp,'wb').write(d)
    print("### %s type=%d dims=%s bytes=%d row_bytes=%d" % (nm,ty,dims2,sz,rb), flush=True)
    iters = 60 if sz>200_000_000 else 150
    r=subprocess.run([EXE,binp,str(ty),str(rb),str(rows),str(dims2[0]),str(iters),"1"],
                     capture_output=True,text=True)
    print(r.stdout.strip() or r.stderr.strip()[:300], flush=True)
    res.append((nm,r.stdout.strip()))
print("=== done ===")
