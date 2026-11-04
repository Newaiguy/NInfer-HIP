
import subprocess, re, os, json, sys
ROOT=r"D:\ninfer-hip-migrate"
BIN=os.path.join(ROOT,"build")
OD=r"C:\Program Files\AMD\ROCm\7.2\bin\llvm-objdump.exe"
OC=r"C:\Program Files\AMD\ROCm\7.2\bin\llvm-objcopy.exe"
def objects(exe):
    fat=os.path.join(BIN,"_tmp_%s.fat"%os.path.basename(exe).replace(".exe",""))
    subprocess.run([OC,"--dump-section",".hip_fat="+fat,exe],check=True,capture_output=True)
    data=open(fat,"rb").read(); os.remove(fat)
    out=[];i=0
    while True:
        i=data.find(b"\x7fELF",i)
        if i<0:break
        # ELF64 header
        if data[i+4]!=2 or data[i+5]!=1: i+=4; continue
        import struct
        e_shoff=struct.unpack_from("<Q",data,i+0x28)[0]
        e_shentsize=struct.unpack_from("<H",data,i+0x3A)[0]
        e_shnum=struct.unpack_from("<H",data,i+0x3C)[0]
        end=i+e_shoff+e_shentsize*e_shnum
        out.append(data[i:end]); i=end
    return out
def vec_counts(obj_bytes):
    p=os.path.join(BIN,"_tmp.obj"); open(p,"wb").write(obj_bytes)
    d=subprocess.run([OD,"-d","--arch-name=amdgcn",p],capture_output=True,text=True,errors="replace").stdout
    os.remove(p)
    res={}; cur=None
    for line in d.splitlines():
        m=re.match(r"^[0-9a-f]{16} (.*):$",line)
        if m: cur=m.group(1); res.setdefault(cur,0); continue
        if cur and line.startswith("\t") and "//" in line: res[cur]+=1
    return {k:v for k,v in res.items() if "vec6kernel" in k and v>0}
tab={}
for tag,exe in [("old6","old6_copy.exe"),("cur","infer_mini_nordc.exe")]:
    path=os.path.join(BIN,exe)
    if not os.path.exists(path): print("missing",path); sys.exit(1)
    tab[tag]={}
    for ob in objects(path):
        for k,v in vec_counts(ob).items():
            tab[tag][k]=max(tab[tag].get(k,0),v)
names=sorted(set(tab["old6"])|set(tab["cur"]))
for n in names:
    a=tab["old6"].get(n,0); b=tab["cur"].get(n,0)
    if a==0 or b==0: continue
    flag=" <<<" if b>a*1.03 else ""
    print("%-90s old6=%5d cur=%5d %+5.1f%%%s"%(n[-90:],a,b,(b-a)*100.0/a,flag))
