
import subprocess, re, os, struct
ROOT=r"D:\ninfer-hip-migrate"; BIN=os.path.join(ROOT,"build")
OD=r"C:\Program Files\AMD\ROCm\7.2\bin\llvm-objdump.exe"
OC=r"C:\Program Files\AMD\ROCm\7.2\bin\llvm-objcopy.exe"
def objects(exe):
    fat=os.path.join(BIN,"_t.fat")
    subprocess.run([OC,"--dump-section",".hip_fat="+fat,exe],check=True,capture_output=True)
    data=open(fat,"rb").read(); os.remove(fat)
    out=[];i=0
    while True:
        i=data.find(b"\x7fELF",i)
        if i<0:break
        if data[i+4]!=2 or data[i+5]!=1: i+=4; continue
        e_shoff=struct.unpack_from("<Q",data,i+0x28)[0]
        e_shentsize=struct.unpack_from("<H",data,i+0x3A)[0]
        e_shnum=struct.unpack_from("<H",data,i+0x3C)[0]
        end=i+e_shoff+e_shentsize*e_shnum
        out.append(data[i:end]); i=end
    return out
def counts(ob):
    p=os.path.join(BIN,"_t.obj"); open(p,"wb").write(ob)
    d=subprocess.run([OD,"-d","--arch-name=amdgcn",p],capture_output=True,text=True,errors="replace").stdout
    os.remove(p)
    res={};cur=None
    for line in d.splitlines():
        m=re.match(r"^[0-9a-f]{16} (.*):$",line)
        if m: cur=m.group(1); res.setdefault(cur,0); continue
        if cur and line.startswith("\t") and "//" in line: res[cur]+=1
    return res
tab={"old6":{},"cur":{}}
for tag,f in [("old6","old6_copy.exe"),("cur","infer_mini_nordc.exe")]:
    for ob in objects(os.path.join(BIN,f)):
        for k,v in counts(ob).items():
            if "vec6kernel" in k: tab[tag][k]=max(tab[tag].get(k,0),v)
rows=[]
for n in set(tab["old6"])|set(tab["cur"]):
    a=tab["old6"].get(n,0); b=tab["cur"].get(n,0)
    m=re.search(r"ggml_type(\d+)ELi(\d+)ELb(\d)ELi(\d+)",n)
    if not m or a==0 or b==0: continue
    rows.append((int(m.group(2)),int(m.group(1)),int(m.group(3)),int(m.group(4)),a,b))
rows.sort()
print("T  type fused KS   old6   cur   ratio")
for T,ty,fu,ks,a,b in rows:
    if T!=1: continue
    print("%d  %3d  %d  %5d  %5d %5d  %+6.1f%%"%(T,ty,fu,ks,a,b,(b-a)*100.0/a))
