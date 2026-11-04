
import subprocess,re
b=r'C:\Program Files\AMD\ROCm\7.2\bin'
o=r'D:\ninfer-hip-migrate\build\objs_cur\iq3s_99.o'
t=subprocess.run([b+r'\llvm-objdump.exe','-t','--arch-name=amdgcn',o],capture_output=True,text=True).stdout
t=t.replace('\n','')
pat=re.compile(r'([0-9a-f]{16}) l\s+\*ABS\*\s+([0-9a-f]{16}) (_ZN6ninfer[^.]*?)\.(num_vgpr|private_seg_size)')
rows=[]
for m in pat.finditer(t):
    name=m.group(3); val=int(m.group(1),16); kind=m.group(4)
    mm=re.search(r'IL9ggml_type21ELi(\d+)ELb(\d)ELi(\d+)EEEv',name)
    if mm and kind=='num_vgpr':
        rows.append((int(mm.group(1)),int(mm.group(2)),int(mm.group(3)),val))
rows.sort()
for r_ in rows[:12]: print("T=%d F=%d KS=%d vgpr=%d"%r_)
print("---nonfused---")
for r_ in rows:
    if r_[1]==0: print("T=%d F=%d KS=%d vgpr=%d"%r_)
