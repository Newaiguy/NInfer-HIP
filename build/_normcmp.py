
import subprocess, os, re, collections
BIN=r"D:\ninfer-hip-migrate\build"
OD=r"C:\Program Files\AMD\ROCm\7.2\bin\llvm-objdump.exe"
def counts(obj):
    out=subprocess.run([OD,"-d","--arch-name=amdgcn",obj],capture_output=True,text=True,errors="replace").stdout
    cur=None; res=collections.Counter()
    for line in out.splitlines():
        m=re.match(r"^[0-9a-f]{16} (\S+):$", line)
        if m: cur=m.group(1); continue
        if cur and line.startswith("\t") and "//" in line: res[cur]+=1
    return res
for idx in (205,211,212):
    for tag in ("old6","cur"):
        p=os.path.join(BIN,"_r_%s_%d.obj"%(tag,idx))
        c=counts(p)
        print(tag,idx,{k.split("IL")[0][-28:]+"|"+k.split("IL",1)[-1][:26]:v for k,v in sorted(c.items())})
    print("---")
