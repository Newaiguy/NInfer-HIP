
import re
t=open('D:/ninfer-hip-migrate/build/_SP_cp.txt','r',encoding='utf-8',errors='replace').read()
i=t.find('===TASK cp32km')
print(repr(t[i:i+200]))
