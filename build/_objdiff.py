
import subprocess, os, hashlib, re, tempfile, collections
root=r"D:\ninfer-hip-migrate"; cwd=os.path.join(root,"build")
rocm=r"C:\Program Files\AMD\ROCm\7.2\bin"
tmp=tempfile.mkdtemp(prefix="objdiff_")
def dump(exe,out):
    p=subprocess.run([os.path.join(rocm,"llvm-objcopy.exe"),"--dump-section",".hip_fat="+out,exe],capture_output=True,text=True)
    if p.returncode!=0: raise SystemExit("objcopy failed: "+p.stderr[-300:])
    return open(out,"rb").read()
def split(buf):
    objs=[]; i=0
    while True:
        j=buf.find(b"\x7fELF",i)
        if j<0: break
        k=buf.find(b"\x7fELF",j+4)
        objs.append(buf[j:k if k>0 else len(buf)])
        if k<0: break
        i=k
    return objs
a=dump(os.path.join(cwd,"old6.exe"),os.path.join(tmp,"o6.fat"))
b=dump(os.path.join(cwd,"infer_mini_nordc.exe"),os.path.join(tmp,"cu.fat"))
oa,ob=split(a),split(b)
print("objects",len(oa),len(ob))
diff=[i for i in range(min(len(oa),len(ob))) if hashlib.sha1(oa[i]).hexdigest()!=hashlib.sha1(ob[i]).hexdigest()]
print("differing:",len(diff),diff,flush=True)
for i in diff:
    pa=os.path.join(tmp,"a.obj"); pb=os.path.join(tmp,"b.obj")
    open(pa,"wb").write(oa[i]); open(pb,"wb").write(ob[i])
    res={}
    for tag,path in (("oa",pa),("ob",pb)):
        p=subprocess.run([os.path.join(rocm,"llvm-objdump.exe"),"-d","--arch-name=amdgcn",path],capture_output=True,text=True,errors="replace")
        cnt=collections.Counter(); cur=None
        for line in p.stdout.splitlines():
            if line and not line.startswith("\t") and line.rstrip().endswith(":") and re.match(r"^[0-9a-f]{16} ",line):
                cur=line.split(" ",1)[1].rstrip(":")
            elif line.startswith("\t") and "//" in line and cur:
                cnt[cur]+=1
        res[tag]={k.split("(")[0]:v for k,v in cnt.items()}
    rows=[]
    for k in set(res["oa"])|set(res["ob"]):
        x=res["oa"].get(k,0); y=res["ob"].get(k,0)
        if x!=y: rows.append((k,x,y))
    if rows:
        print("\n=== obj %d (bytes %d -> %d) %d syms differ"%(i,len(oa[i]),len(ob[i]),len(rows)))
        for k,x,y in sorted(rows,key=lambda t:-abs(t[2]-t[1]))[:5]:
            print("   %-60s %6d -> %6d (%+d)"%(k[:60],x,y,y-x))
print("\nDONE")
