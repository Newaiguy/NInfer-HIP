
import re,glob
for f in sorted(glob.glob('D:/ninfer-hip-migrate/build/_LG_*.txt'))+['D:/ninfer-hip-migrate/build/_RM_ar12k.txt']:
    t=open(f,'r',encoding='utf-8',errors='replace').read()
    i=t.find('===TASK'); gen=t[i:t.find('===IDS')] if i>=0 else ''
    e=re.findall(r'===END[^\n]*',t)
    print(f.split('/')[-1].ljust(18), re.sub(r'\s+',' ',gen)[:60], '|', e[-1] if e else 'running')
