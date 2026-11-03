
import re
t=open('D:/ninfer-hip-migrate/build/_MT_96kMTP1.txt','r',encoding='utf-8',errors='replace').read()
print('acc',re.findall(r'accepted=(\d+)',t))
print(re.findall(r'===END[^\n]*',t))
print(re.findall(r'===TASK[^|]*\|([^|]*)',t))
