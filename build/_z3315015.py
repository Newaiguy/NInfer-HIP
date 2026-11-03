
import io,re
for f in ('_V1','_V2'):
    t=io.open('D:/ninfer-hip-migrate/build/%s.txt'%f,'rb').read().decode('utf-8','replace')
    m=re.search(r'===TASK[^\n]*\n(.*?)\n===IDS([^\n]*)\n',t,re.S)
    print('=====',f)
    if m: print('BODY:',repr(m.group(1)[:400])); print('IDS:',m.group(2)[:200])
    else: print(repr(t[:300]))
    e=re.search(r'===END[^\n]*',t); print('END:',e.group(0) if e else None)
