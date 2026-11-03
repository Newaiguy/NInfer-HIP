
import io,re
for t in (300,500,1000,2000,4000):
    s=io.open('D:/ninfer-hip-migrate/build/_C%d.txt'%t,'rb').read().decode('utf-8','replace')
    m=re.search(r'===TASK[^\n]*\n(.*?)\n===IDS',s,re.S)
    e=re.search(r'===END[^\n]*',s)
    print(t,'|',(e.group(0) if e else 'NOEND'))
    print('   BODY:',repr((m.group(1) if m else s[:200])[:200]))
