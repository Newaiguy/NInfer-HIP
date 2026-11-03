
import re
for f in ['_RM_mtp12k.txt','_RM_mtp12kdw2.txt','_RM_mtp12kdw3.txt','_RM_ar12k.txt']:
    t=open('D:/ninfer-hip-migrate/build/'+f,'r',encoding='utf-8',errors='replace').read()
    acc=re.findall(r'accepted=(\d+)',t); e=re.findall(r'===END[^\n]*',t)
    print(f.ljust(22),'acc',acc,'|',e[-1] if e else 'running')
