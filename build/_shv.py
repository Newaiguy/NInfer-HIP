
import re,glob,os
for f in sorted(glob.glob('D:/ninfer-hip-migrate/build/_V_*.txt')):
    t=open(f,'r',encoding='utf-8',errors='replace').read()
    m=re.findall(r'===TASK[^\n]*===([^=]*)',t)
    end=re.findall(r'===END[^\n]*',t)
    a=m[0].strip().split(chr(10))[0][:40] if m else ''
    print(os.path.basename(f),'|',repr(a),'|',end[0] if end else 'RUNNING')
