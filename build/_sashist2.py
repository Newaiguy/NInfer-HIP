import subprocess, os, re, collections
ROCM=r"C:\Program Files\AMD\ROCm\7.2\bin"
OBJDUMP=os.path.join(ROCM,"llvm-objdump.exe")
bd=r"D:\ninfer-hip-migrate\build"
def objs(path):
    data=open(path,"rb").read(); idx=[];i=0
    while True:
        j=data.find(b"\x7fELF",i)
        if j<0: break
        idx.append(j); i=j+4
    return [data[j:(idx[k+1] if k+1<len(idx) else len(data))] for k,j in enumerate(idx)]
FATS={"old6":os.path.join(bd,"_fat_old6.bin"),"new":os.path.join(bd,"_fat_new.bin")}
SYMS={
 "F0K5120":"_ZN6ninfer3ops4gguf6detail3vec6kernelIL9ggml_type21ELi1ELb0ELi5120EEEvNS2_7VecArgsE",
 "F1K5120":"_ZN6ninfer3ops4gguf6detail3vec6kernelIL9ggml_type21ELi1ELb1ELi5120EEEvNS2_7VecArgsE",
 "F0K17408":"_ZN6ninfer3ops4gguf6detail3vec6kernelIL9ggml_type21ELi1ELb0ELi17408EEEvNS2_7VecArgsE",
 "F0K6144":"_ZN6ninfer3ops4gguf6detail3vec6kernelIL9ggml_type21ELi1ELb0ELi6144EEEvNS2_7VecArgsE",
}
cache={k:objs(v) for k,v in FATS.items()}
def hist(obj,sym):
    p=os.path.join(bd,"_h.o"); open(p,"wb").write(obj)
    d=subprocess.run([OBJDUMP,"-d","--arch-name=amdgcn",p],capture_output=True,text=True,encoding="utf-8",errors="replace").stdout
    c=collections.Counter(); on=False; n=0
    for line in d.splitlines():
        if line and not line.startswith(" ") and line.rstrip().endswith(":") and "_ZN" in line:
            on = sym in line; continue
        if not on: continue
        m=re.match(r"\s+([a-z][a-z0-9_.]+)",line)
        if m and "//" in line: c[m.group(1)]+=1; n+=1
    return c,n
for tag,sym in SYMS.items():
    res={}
    for k in ("old6","new"):
        hit=[o for o in cache[k] if sym.encode() in o]
        res[k]= hist(hit[0],sym) if hit else (collections.Counter(),0)
    (a,na),(b,nb)=res["old6"],res["new"]
    diffs=[(k,a.get(k,0),b.get(k,0)) for k in set(a)|set(b) if a.get(k,0)!=b.get(k,0)]
    diffs.sort(key=lambda t:-abs(t[1]-t[2]))
    print(tag,"instr old=%d new=%d delta=%d"%(na,nb,nb-na))
    for k,x,y in diffs[:6]: print("   %-24s %6d %6d"%(k,x,y))
