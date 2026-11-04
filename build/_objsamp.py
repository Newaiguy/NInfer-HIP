
import subprocess, os, hashlib, tempfile, re, collections
root=r"D:\ninfer-hip-migrate"; cwd=os.path.join(root,"build")
rocm=r"C:\Program Files\AMD\ROCm\7.2\bin"
tmp=tempfile.mkdtemp(prefix="od_")
def dump(exe,tag):
    p=os.path.join(tmp,tag+".fat")
    subprocess.run([os.path.join(rocm,"llvm-objcopy.exe"),"--dump-section",".hip_fat="+p,exe],check=True,capture_output=True)
    buf=open(p,"rb").read(); objs=[]; i=0
    while True:
        j=buf.find(b"\x7fELF",i)
        if j<0: break
        k=buf.find(b"\x7fELF",j+4)
        objs.append(buf[j:k if k>0 else len(buf)])
        if k<0: break
        i=k
    return objs
oa=dump(os.path.join(cwd,"_old6copy.exe"),"o6")
ob=dump(os.path.join(cwd,"infer_mini_nordc.exe"),"cu")
def syms(blob):
    p=os.path.join(tmp,"s.obj"); open(p,"wb").write(blob)
    r=subprocess.run([os.path.join(rocm,"llvm-objdump.exe"),"-d","--arch-name=amdgcn",p],capture_output=True,text=True,errors="replace")
    cnt=collections.Counter(); cur=None
    for line in r.stdout.splitlines():
        if line and not line.startswith("\t") and re.match(r"^[0-9a-f]{16} ",line) and line.rstrip().endswith(":"):
            cur=line.split(" ",1)[1].rstrip(":")
        elif line.startswith("\t") and "//" in line and cur:
            cnt[cur]+=1
    return cnt
for idx in [3]:
    a=syms(oa[idx]); b=syms(ob[idx])
    keys=sorted(set(a)|set(b))
    print("=== obj",idx)
    for k in keys:
        x,y=a.get(k,0),b.get(k,0)
        print("  %-70s %6d %6d %+d"%(k.split("(")[0][:70],x,y,y-x))
