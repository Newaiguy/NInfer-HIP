
import subprocess, os, re
build=r"D:\ninfer-hip-migrate\build"; ROC=r"C:\Program Files\AMD\ROCm\7.2\bin"
objcopy=os.path.join(ROC,"llvm-objcopy.exe"); objdump=os.path.join(ROC,"llvm-objdump.exe")
def split_objs(exe,tag):
    fat=os.path.join(build,"_tv_%s.fat"%tag)
    subprocess.run([objcopy,"--dump-section",".hip_fat="+fat,exe],check=True,capture_output=True)
    data=open(fat,"rb").read(); os.remove(fat)
    offs=[]; i=0
    while True:
        j=data.find(b"\x7fELF",i)
        if j<0: break
        offs.append(j); i=j+4
    return [data[o:(offs[k+1] if k+1<len(offs) else len(data))] for k,o in enumerate(offs)]
for tag,exe in (("old6","old6.exe"),("cur","infer_mini_nordc.exe")):
    objs=split_objs(os.path.join(build,exe),tag)
    for idx in (14,16):
        p=os.path.join(build,"_tt_%s_%d.obj"%(tag,idx)); open(p,"wb").write(objs[idx])
        out=subprocess.run([objdump,"-t","--arch-name=amdgcn",p],capture_output=True,text=True,errors="replace").stdout
        hits=[l for l in out.splitlines() if "num_vgpr" in l]
        print(tag,"obj",idx,"num_vgpr lines",len(hits))
        for l in hits[:6]: print("   ",l.strip()[:150])
