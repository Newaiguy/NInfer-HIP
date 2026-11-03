
import io,re
for t in (0,5,15,30,45):
    s=io.open('D:/ninfer-hip-migrate/build/_D%d.txt'%t,'rb').read().decode('utf-8','replace')
    m=re.search(r'===TASK[^\n]*\n(.*?)\n===IDS',s,re.S)
    e=re.search(r'===END[^\n]*',s)
    print('after=%2d'%t,'|',(e.group(0) if e else 'NOEND'),'| BODY:',repr((m.group(1) if m else s[:200])[:130]))
