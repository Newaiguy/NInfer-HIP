
import re
d=open('D:/ninfer-hip-migrate/build/_mtroute.txt',encoding='utf-8',errors='replace').read()
lines=[l for l in d.splitlines() if '[mt-route]' in l or '[mtp-tdbg]' in l or '[mt-path]' in l]
for l in lines[:40]: print(l.strip())
print('--- tail ---')
for l in lines[-10:]: print(l.strip())
print('counts', len(lines))
