
import re,glob,os
for f in sorted(glob.glob('D:/ninfer-hip-migrate/build/_SP_*.txt')):
    t=open(f,'r',encoding='utf-8',errors='replace').read()
    sp=re.findall(r'\[simt-splits\][^\n]*',t)
    end=re.findall(r'===END[^\n]*',t)
    body=re.findall(r'===TASK[^|]*\|([^|\n]*)',t)
    print(os.path.basename(f), (sp[0].strip() if sp else 'no-splits'), '|', (body[0].strip()[:40] if body else ''), '|', (end[0] if end else 'RUNNING'))
