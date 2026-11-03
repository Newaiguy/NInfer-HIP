
import re
p='D:/ninfer-hip-migrate/build/_RM_mtp12k.txt'
t=open(p,'r',encoding='utf-8',errors='replace').read()
print('LEN',len(t))
print('accepted seq:',re.findall(r'accepted=(\d+)',t))
for l in t.splitlines():
    if 'finish=' in l or 'decode=' in l: print(l[:220])
