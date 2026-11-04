import subprocess, os, re, collections, sys
ROCM=r"C:\Program Files\AMD\ROCm\7.2\bin"
OBJCOPY=os.path.join(ROCM,"llvm-objcopy.exe"); OBJDUMP=os.path.join(ROCM,"llvm-objdump.exe")
root=r"D:\ninfer-hip-migrate"; bd=os.path.join(root,"build")
SYM=b"_ZN6ninfer3ops4gguf6detail3vec6kernelIL9ggml_type21ELi1ELb0ELi5120EEEvNS2_7VecArgsE"
def fat(exe,tag):
    out=os.path.join(bd,"_fat_%s.bin"%tag)
    if not os.path.exists(out):
        subprocess.run([OBJCOPY,"--dump-section",".hip_fat="+out,exe],check=True,capture_output=True)
    return open(out,"rb").read()
def objs(data):
    idx=[];i=0
    while True:
        j=data.find(b"\x7fELF",i)
        if j<0: break
        idx.append(j); i=j+4
    out=[]
    for k,j in enumerate(idx):
        e=idx[k+1] if k+1<len(idx) else len(data)
        out.append(data[j:e])
    return out
def hist(exe,tag):
    data=fat(exe,tag); os_=objs(data)
    hit=[o for o in os_ if SYM in o]
    print(tag,"objects",len(os_),"containing sym",len(hit),flush=True)
    if not hit: return None
    p=os.path.join(bd,"_hot_%s.o"%tag); open(p,"wb").write(hit[0])
    d=subprocess.run([OBJDUMP,"-d","--arch-name=amdgcn",p],capture_output=True,text=True,encoding="utf-8",errors="replace").stdout
    c=collections.Counter(); on=False; n=0
    for line in d.splitlines():
        if line and not line.startswith(" ") and line.rstrip().endswith(":") and "_ZN" in line:
            on = SYM.decode() in line
            continue
        if not on: continue
        m=re.match(r"\s+([a-z][a-z0-9_.]+)",line)
        if m and "//" in line:
            c[m.group(1)]+=1; n+=1
    print(tag,"instr",n,flush=True)
    return c
a=hist(os.path.join(bd,"old6.exe"),"old6"); b=hist(os.path.join(bd,"infer_mini_nordc.exe"),"new")
keys=sorted(set(list(a or {}) + list(b or {})), key=lambda k:-((a or {}).get(k,0)+(b or {}).get(k,0)))
print("%-28s %8s %8s"%("opcode","old6","new"))
for k in keys[:22]:
    print("%-28s %8d %8d"%(k,(a or {}).get(k,0),(b or {}).get(k,0)))
