
import subprocess, os, re
build=r"D:\ninfer-hip-migrate\build"; ROC=r"C:\Program Files\AMD\ROCm\7.2\bin"
objcopy=os.path.join(ROC,"llvm-objcopy.exe")
def split_objs(exe):
    fat=os.path.join(build,"_tmpv.fat")
    subprocess.run([objcopy,"--dump-section",".hip_fat="+fat,exe],check=True,capture_output=True)
    data=open(fat,"rb").read(); os.remove(fat)
    offs=[]; i=0
    while True:
        j=data.find(b"\x7fELF",i)
        if j<0: break
        offs.append(j); i=j+4
    return [data[o:(offs[k+1] if k+1<len(offs) else len(data))] for k,o in enumerate(offs)]
NRE=re.compile(rb"_ZN6ninfer3ops40causal_attention_prompt_bf16_wmma_kernel[A-Za-z0-9_]+|_ZN6ninfer3ops\d+causal_decode_t1_simt[A-Za-z0-9_]+")
def pairs(ob):
    out={}
    for m in re.finditer(rb"\xa9\.num_vgpr", ob):
        i=m.start()
        prev=None
        for nm in NRE.finditer(ob, 0, i):
            prev=nm.group(0)
        if prev is None: continue
        b=ob[i+10]
        if b==0xcc: v=ob[i+11]
        elif b==0xcd: v=int.from_bytes(ob[i+11:i+13],"little")
        elif b==0xce: v=int.from_bytes(ob[i+11:i+15],"little")
        else: v=b
        out[prev.decode()]=v
    return out
def collect(exe):
    d={}
    for ob in split_objs(exe): d.update(pairs(ob))
    return d
A=collect(os.path.join(build,"old6.exe")); B=collect(os.path.join(build,"infer_mini_nordc.exe"))
print("kernels old6=%d cur=%d"%(len(A),len(B)))
for k in sorted(set(A)|set(B)):
    va,vb=A.get(k),B.get(k)
    if va!=vb:
        print("VGPR DIFF %s: %s -> %s"%(k[-46:],va,vb))
print("checked",len(set(A)&set(B)),"common; differing above")
