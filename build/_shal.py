
import re,glob
for f in sorted(glob.glob('D:/ninfer-hip-migrate/build/_AL_*.txt'))+sorted(glob.glob('D:/ninfer-hip-migrate/build/_MT_*.txt')):
    t=open(f,'r',encoding='utf-8',errors='replace').read()
    i=t.find('===TASK'); gen=re.sub(r'\s+',' ',t[i:t.find('===IDS')]) if i>=0 else ''
    e=re.findall(r'===END[^\n]*',t)
    print(f.split('/')[-1].ljust(18), gen[:50],'|', e[-1] if e else 'running')
