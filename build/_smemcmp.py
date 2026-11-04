
import subprocess, os, re, collections
build=r"D:\ninfer-hip-migrate\build"; objdump=r"C:\Program Files\AMD\ROCm\7.2\bin\llvm-objdump.exe"
def meta(tag,idx,keys):
    p=os.path.join(build,"_tt_%s_%d.obj"%(tag,idx))
    out=subprocess.run([objdump,"-t","--arch-name=amdgcn",p],capture_output=True,text=True,errors="replace").stdout
    d=collections.defaultdict(list)
    for l in out.splitlines():
        if any(k in l for k in keys):
            m=re.match(r"^([0-9a-f]+)\s+l\s+\*ABS\*\s+[0-9a-f]+\s+(\S+)", l.strip())
            if m: d[m.group(2)].append(int(m.group(1),16))
    return d
for idx in (14,15,155,156,157):
    pa=os.path.join(build,"_tt_old6_%d.obj"%idx); pb=os.path.join(build,"_tt_cur_%d.obj"%idx)
    if not (os.path.exists(pa) and os.path.exists(pb)): print("obj",idx,"not dumped"); continue
    a=meta("old6",idx,["segment_fixed_size","shared"]); b=meta("cur",idx,["segment_fixed_size","shared"])
    diff=[(k,sorted(a.get(k,[])),sorted(b.get(k,[]))) for k in set(a)|set(b) if sorted(a.get(k,[]))!=sorted(b.get(k,[]))]
    print("obj",idx,"meta-differing",len(diff))
    for k,x,y in diff[:6]: print("   ",k[-50:],x,"->",y)
