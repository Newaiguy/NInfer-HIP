
import re
t=open('D:/ninfer-hip-migrate/build/_SP_cp.txt','r',encoding='utf-8',errors='replace').read()
m=re.search(r'===TASK cp32km===([^|]*)\|',t)
print('ANSWER:',repr(m.group(1).strip()[:60]) if m else None)
