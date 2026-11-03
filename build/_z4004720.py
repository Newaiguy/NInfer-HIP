
import io,re
exp={1:"apple",5:"engine",10:"jacket",15:"orange",20:"tunnel"}
for t in (1,5,10,15,20):
    s=io.open('D:/ninfer-hip-migrate/build/_K%d.txt'%t,'rb').read().decode('utf-8','replace')
    m=re.search(r'===TASK[^\n]*\n(.*?)\n===IDS',s,re.S)
    e=re.search(r'===END[^\n]*',s)
    b=(m.group(1) if m else s[:200])[:120].replace('\r','')
    print('rec%-2d exp=%-7s got=%r  %s'%(t,exp[t],b, (e.group(0)[-40:] if e else '')))
