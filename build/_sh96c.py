
import re
for f in ['_V_96k.txt']:
    t=open('D:/ninfer-hip-migrate/build/'+f,'r',encoding='utf-8',errors='replace').read()
    m=re.findall(r'===TASK[^\n]*===([\s\S]{0,40})',t)
    print(f,repr(m[0][:30]) if m else 'nodata', re.findall(r'===END[^\n]*',t))
