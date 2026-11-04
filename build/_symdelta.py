
import subprocess, struct, os, re, collections, json
BIN=r"D:\ninfer-hip-migrate\build"
OD=r"C:\Program Files\AMD\ROCm\7.2\bin\llvm-objdump.exe"
OC=r"C:\Program Files\AMD\ROCm\7.2\bin\llvm-objcopy.exe"
def objects(exe,tag):
    fat=os.path.join(BIN,"_q_%s.fat"%tag)
    subprocess.run([OC,"--dump-section",".hip_fat="+fat,exe],check=True,capture_output=True)
    d=open(fat,"rb").read(); os.remove(fat)
    out=[];i=0
    while True:
        i=d.find(b"\x7fELF",i)
        if i<0: break
        sh=struct.unpack_from("<Q",d,i+0x28)[0]; es=struct.unpack_from("<H",d,i+0x3A)[0]; sn=struct.unpack_from("<H",d,i+0x3C)[0]
        out.append(d[i:i+sh+es*sn]); i=i+sh+es*sn
    return out
A=objects(os.path.join(BIN,"old6_copy.exe"),"old6"); B=objects(os.path.join(BIN,"infer_mini_nordc.exe"),"cur")
diff=[i for i in range(min(len(A),len(B))) if A[i]!=B[i]]
def counts(blob,tag,idx):
    p=os.path.join(BIN,"_s_%s_%d.obj"%(tag,idx)); open(p,"wb").write(blob)
    out=subprocess.run([OD,"-d","--arch-name=amdgcn",p],capture_output=True,text=True,errors="replace").stdout
    os.remove(p)
    cur=None; res=collections.Counter()
    for line in out.splitlines():
        m=re.match(r"^[0-9a-f]{16} (\S+):$", line)
        if m: cur=m.group(1); continue
        if cur and line.startswith("\t") and "//" in line: res[cur]+=1
    return res
rows=[]
for idx in diff:
    ca=counts(A[idx],"old6",idx); cb=counts(B[idx],"cur",idx)
    names=set(ca)|set(cb)
    for n in names:
        if ca[n]!=cb[n]:
            rows.append((idx,n,ca[n],cb[n]))
rows.sort(key=lambda r:-abs(r[2]-r[3]))
print("diff objects:",len(diff),"differing symbols:",len(rows))
for idx,n,a,b in rows[:45]:
    print(idx,a,"->",b,"|",n[:110])
json.dump([[i,n,a,b] for i,n,a,b in rows],open(os.path.join(BIN,"_symdelta.json"),"w"),indent=1)
