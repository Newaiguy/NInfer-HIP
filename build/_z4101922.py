
import io,re
for f in ('_L1','_L2','_L3'):
    s=io.open('D:/ninfer-hip-migrate/build/%s.txt'%f,'rb').read().decode('utf-8','replace')
    m=re.search(r'===TASK[^\n]*\n(.*?)\n===IDS',s,re.S)
    e=re.search(r'===END[^\n]*',s)
    print('=====',f,(e.group(0) if e else 'NOEND'))
    print(repr((m.group(1) if m else s[:300])[:900]))
