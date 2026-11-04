
import subprocess
b=r'C:\Program Files\AMD\ROCm\7.2\bin'
o=r'D:\ninfer-hip-migrate\build\objs_cur\iq3s_99.o'
t=subprocess.run([b+r'\llvm-objdump.exe','-t','--arch-name=amdgcn',o],capture_output=True,text=True).stdout
lines=t.splitlines()
cur=None
for ln in lines:
    if 'num_vgpr' in ln:
        cur=ln
    elif cur is not None:
        cur+=' '+ln.strip()
        if '.num_vgpr' in cur:
            import re
            m=re.search(r'IL9ggml_type21ELi(\d+)ELb(\d)ELi(\d+)EEEvNS2_?\s*7VecArgsE\.num_vgpr\s+\*ABS\*\s+([0-9a-f]+)',cur.replace('\n',' '))
            if m: print("T=%s F=%s KS=%s vgpr=%d"%(m.group(1),m.group(2),m.group(3),int(m.group(4),16)))
            cur=None
