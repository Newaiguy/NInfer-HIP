import subprocess, os, re
build=r"D:\ninfer-hip-migrate\build"
ROC=r"C:\Program Files\AMD\ROCm\7.2\bin"
objcopy=os.path.join(ROC,"llvm-objcopy.exe"); objdump=os.path.join(ROC,"llvm-objdump.exe")
def objs(exe):
    fat=os.path.join(build,"_tmp.fat")
    subprocess.run([objcopy,"--dump-section",".hip_fat="+fat,exe],check=True)
    d=open(fat,"rb").read(); offs=[]; i=0
    while True:
        j=d.find(b"\x7fELF",i)
        if j<0: break
        offs.append(j); i=j+4
    out={}
    for k,o in enumerate(offs):
        end=offs[k+1] if k+1<len(offs) else len(d)
        ob=d[o:end]
        m=re.search(rb"_ZN6ninfer3ops4gguf6detail3vec6kernel[A-Za-z0-9_]+",ob)
        if m: out[m.group(0).decode()]=ob
    return out
def short(n):
    m=re.search(r"ggml_type(\d+)ELi(\d+)ELb(\d)ELi(\d+)",n)
    return ("t%s_T%s_F%s_K%s"%m.groups()) if m else n[:26]
def ninstr(ob):
    f=os.path.join(build,"_tmp.obj"); open(f,"wb").write(ob)
    p=subprocess.run([objdump,"-d","--arch-name=amdgcn",f],capture_output=True,text=True,errors="replace")
    return sum(1 for ln in p.stdout.splitlines() if ln.startswith("\t") and "//" in ln)
a=objs(os.path.join(build,"old6.exe")); b=objs(os.path.join(build,"infer_mini_nordc.exe"))
rows=[]
for k in sorted(set(a)&set(b)):
    rows.append((short(k),ninstr(a[k]),ninstr(b[k])))
for na,x,y in sorted(rows): print("%-20s old6=%5d cur=%5d delta=%+d"%(na,x,y,y-x))
