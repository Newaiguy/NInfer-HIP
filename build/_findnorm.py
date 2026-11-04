
import subprocess, struct, os
ROOT=r"D:\ninfer-hip-migrate"; BIN=os.path.join(ROOT,"build")
OC=r"C:\Program Files\AMD\ROCm\7.2\bin\llvm-objcopy.exe"
def objects(exe,tag):
    fat=os.path.join(BIN,"_t_%s.fat"%tag)
    subprocess.run([OC,"--dump-section",".hip_fat="+fat,exe],check=True,capture_output=True)
    d=open(fat,"rb").read(); os.remove(fat)
    out=[];i=0
    while True:
        i=d.find(b"\x7fELF",i)
        if i<0: break
        sh=struct.unpack_from("<Q",d,i+0x28)[0]; es=struct.unpack_from("<H",d,i+0x3A)[0]; sn=struct.unpack_from("<H",d,i+0x3C)[0]
        out.append(d[i:i+sh+es*sn]); i=i+sh+es*sn
    return out
for tag,exe in (("old6","old6_copy.exe"),("cur","infer_mini_nordc.exe")):
    obs=objects(os.path.join(BIN,exe),tag)
    hits=[(i,o) for i,o in enumerate(obs) if b"rmsnorm" in o.lower() and b"kernel" in o.lower()]
    print(tag,"objects",len(obs),"with rmsnorm:",[i for i,_ in hits])
    for i,o in hits[:3]:
        open(os.path.join(BIN,"_r_%s_%d.obj"%(tag,i)),"wb").write(o)
        names=set()
        for m in b"".join([o]).split(b"\x00"):
            if b"rmsnorm" in m.lower() and b"kernel" in m:
                try: names.add(m.decode("ascii","ignore"))
                except: pass
        print("  obj",i,"names:",sorted(names)[:3])
