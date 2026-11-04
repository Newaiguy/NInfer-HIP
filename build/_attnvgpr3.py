
import subprocess, os, re, collections
build=r"D:\ninfer-hip-migrate\build"; objdump=r"C:\Program Files\AMD\ROCm\7.2\bin\llvm-objdump.exe"
def parse(tag,idx):
    p=os.path.join(build,"_tt_%s_%d.obj"%(tag,idx))
    if not os.path.exists(p): return None
    out=subprocess.run([objdump,"-t","--arch-name=amdgcn",p],capture_output=True,text=True,errors="replace").stdout
    d=collections.defaultdict(list)
    for l in out.splitlines():
        if "num_vgpr" in l:
            m=re.match(r"^([0-9a-f]+)\s+l\s+\*ABS\*\s+[0-9a-f]+\s+(\S+)", l.strip())
            if m: d[m.group(2)].append(int(m.group(1),16))
    return d
for idx in (14,16):
    a=parse("old6",idx); b=parse("cur",idx)
    if not a or not b: print("obj",idx,"missing"); continue
    diffs=0
    for k in sorted(set(a)|set(b)):
        if sorted(a.get(k,[]))!=sorted(b.get(k,[])):
            diffs+=1
            print("obj%-3d %s\n   old6=%s cur=%s"%(idx,k[-58:],sorted(a.get(k,[])),sorted(b.get(k,[]))))
    print("obj",idx,"symbols",len(set(a)|set(b)),"vgpr-differing",diffs)
