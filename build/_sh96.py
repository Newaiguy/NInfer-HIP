
import re
t=open('D:/ninfer-hip-migrate/build/_MT_96kMTP2.txt','r',encoding='utf-8',errors='replace').read()
print('LEN',len(t))
print('acc',re.findall(r'accepted=(\d+)',t))
print(re.findall(r'===END[^\n]*',t))
