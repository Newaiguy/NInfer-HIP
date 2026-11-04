
import subprocess,re,sys
b=r'C:\Program Files\AMD\ROCm\7.2\bin'
def vgpr(path):
    t=subprocess.run([b+r'\llvm-objdump.exe','-t','--arch-name=amdgcn',path],capture_output=True,text=True).stdout
    t=t.replace('\n','')
    pat=re.compile(r'([0-9a-f]{16}) l\s+\*ABS\*\s+([0-9a-f]{16}) (_ZN6ninfer[^.]*?)\.(num_vgpr|private_seg_size)')
    out={}
    for m in pat.finditer(t):
        name=m.group(3); val=int(m.group(1),16); kind=m.group(4)
        mm=re.search(r'IL9ggml_type21ELi(\d+)ELb(\d)ELi(\d+)EEEv',name)
        if mm and kind=='num_vgpr':
            out[(int(mm.group(1)),int(mm.group(2)),int(mm.group(3)))]=val
        mm2=re.search(r'IL9ggml_type21ELi(\d+)ELb(\d)ELi(\d+)EEEv',name)
    return out
old=vgpr(r'D:\ninfer-hip-migrate\build\old6_iq3sv.o')
cur=vgpr(r'D:\ninfer-hip-migrate\build\objs_cur\iq3s_99.o')
keys=sorted(set(old)|set(cur))
for k in keys:
    o=old.get(k); c=cur.get(k)
    mark='  <-- DIFF' if o!=c else ''
    if k[0]==1 or mark: print("T=%d F=%d KS=%d old=%s cur=%s%s"%(k[0],k[1],k[2],o,c,mark))
