
import subprocess, os, hashlib, tempfile
root=r"D:\ninfer-hip-migrate"; cwd=os.path.join(root,"build")
rocm=r"C:\Program Files\AMD\ROCm\7.2\bin"
tmp=tempfile.mkdtemp(prefix="objnm_")
log=open(os.path.join(cwd,"_objnames.txt"),"w",encoding="utf-8")
def dump(exe,tag):
    p=os.path.join(tmp,tag+".fat")
    r=subprocess.run([os.path.join(rocm,"llvm-objcopy.exe"),"--dump-section",".hip_fat="+p,exe],capture_output=True,text=True)
    if r.returncode!=0: log.write("DUMP FAIL %s: %s\n"%(tag,r.stderr[-300:])); log.close(); raise SystemExit(1)
    buf=open(p,"rb").read()
    objs=[]; i=0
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
log.write("objects %d %d\n"%(len(oa),len(ob)))
diff=[i for i in range(min(len(oa),len(ob))) if hashlib.sha1(oa[i]).hexdigest()!=hashlib.sha1(ob[i]).hexdigest()]
log.write("differing %d: %s\n"%(len(diff),diff))
for i in diff:
    for tag,blob in (("old6",oa[i]),("cur",ob[i])):
        p=os.path.join(tmp,"x.obj"); open(p,"wb").write(blob)
        r=subprocess.run([os.path.join(rocm,"llvm-objdump.exe"),"-t","--arch-name=amdgcn",p],capture_output=True,text=True,errors="replace")
        names=set()
        for line in r.stdout.splitlines():
            if ".text" in line:
                nm=line.split()[-1]
                if nm.startswith("_Z"): names.add(nm)
        short=sorted({n[:90] for n in names})
        log.write("\n[obj %d] %s bytes=%d nsym=%d\n"%(i,tag,len(blob),len(names)))
        for s in short[:8]: log.write("   %s\n"%s)
log.write("\nDONE\n"); log.close()
print("finished")
