
import re
for f in ['_MT_longMTP2.txt']:
    t=open('D:/ninfer-hip-migrate/build/'+f,'r',encoding='utf-8',errors='replace').read()
    print(f,re.findall(r'accepted=(\d+)',t), re.findall(r'===END[^\n]*',t))
