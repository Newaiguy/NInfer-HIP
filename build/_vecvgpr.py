import subprocess, os, re, sys, json
build=r"D:\ninfer-hip-migrate\build"
ROC=r"C:\Program Files\AMD\ROCm\7.2\bin"
objcopy=os.path.join(ROC,"llvm-objcopy.exe")
def split_objs(exe):
    fat=os.path.join(build,"_tmp.fat")
    subprocess.run([objcopy,"--dump-section",".hip_fat="+fat,exe],check=True)
    data=open(fat,"rb").read()
    offs=[]; i=0
    while True:
        j=data.find(b"\x7fELF",i)
        if j<0: break
        offs.append(j); i=j+4
    objs=[]
    for k,o in enumerate(offs):
        end=offs[k+1] if k+1<len(offs) else len(data)
        objs.append(data[o:end])
    return objs
def name_of(ob):
    m=re.search(rb"_ZN6ninfer3ops4gguf6detail3vec6kernel[A-Za-z0-9_]+", ob)
    return m.group(0).decode() if m else None
def vgpr_of(ob):
    i=ob.find(b"\xa9.num_vgpr")
    if i<0: return None
    b=ob[i+10]
    if b==0xcc: return ob[i+11]
    if b==0xcd: return int.from_bytes(ob[i+11:i+13],"little")
    if b==0xce: return int.from_bytes(ob[i+11:i+15],"little")
    return b
def collect(exe):
    out={}
    for ob in split_objs(exe):
        nm=name_of(ob)
        if not nm: continue
        out[nm]=vgpr_of(ob)
    return out
a=collect(os.path.join(build,"old6.exe"))
b=collect(os.path.join(build,"infer_mini_nordc.exe"))
keys=sorted(set(a)|set(b))
def short(n):
    m=re.search(r"ggml_type(\d+),ELi(\d+),ELb(\d),ELi(\d+)", n)
    return "type%s_T%s_F%s_KS%s"%m.groups() if m else n[:40]
rows=[]
for k in keys:
    va,vb=a.get(k),b.get(k)
    if va!=vb: rows.append((short(k),va,vb))
print("instances old6=%d cur=%d differing=%d"%(len(a),len(b),len(rows)))
for r in sorted(rows): print(r)
