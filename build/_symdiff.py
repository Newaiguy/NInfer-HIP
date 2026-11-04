import subprocess, os, re, collections, hashlib
ROCM=r"C:\Program Files\AMD\ROCm\7.2\bin"; OBJDUMP=os.path.join(ROCM,"llvm-objdump.exe")
bd=r"D:\ninfer-hip-migrate\build"
def objs(path):
    data=open(path,"rb").read(); idx=[];i=0
    while True:
        j=data.find(b"\x7fELF",i)
        if j<0: break
        idx.append(j); i=j+4
    return [data[j:(idx[k+1] if k+1<len(idx) else len(data))] for k,j in enumerate(idx)]
A=objs(os.path.join(bd,"_fat_old6.bin")); B=objs(os.path.join(bd,"_fat_new.bin"))
diff=[i for i in range(min(len(A),len(B))) if hashlib.md5(A[i]).hexdigest()!=hashlib.md5(B[i]).hexdigest()]
print("diff objects",len(diff),diff[:40],flush=True)
def syms(obj):
    p=os.path.join(bd,"_s.o"); open(p,"wb").write(obj)
    d=subprocess.run([OBJDUMP,"-d","--arch-name=amdgcn",p],capture_output=True,text=True,encoding="utf-8",errors="replace").stdout
    cur=None; out={}
    for line in d.splitlines():
        if line and not line.startswith(" ") and line.rstrip().endswith(":") and "_ZN" in line:
            cur=line.split()[-1]; out.setdefault(cur,0); continue
        if cur and re.match(r"\s+[a-z][a-z0-9_.]+",line) and "//" in line: out[cur]+=1
    return out
for i in diff[:12]:
    a=syms(A[i]); b=syms(B[i])
    rows=[(k,a[k],b.get(k,0)) for k in a if abs(b.get(k,0)-a[k])>15]
    rows.sort(key=lambda t:-abs(t[2]-t[1]))
    print("== obj",i,"syms",len(a),len(b),flush=True)
    for k,x,y in rows[:3]:
        nm=k[:70]
        print("   %-70s %6d %6d"%(nm,x,y),flush=True)
