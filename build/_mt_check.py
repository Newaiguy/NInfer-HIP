
import re
d=open('D:/ninfer-hip-migrate/build/_mtpath.txt',encoding='utf-8',errors='replace').read()
for line in d.splitlines():
    if '[mt-path]' in line or '[mtp-tdbg]' in line:
        print(line.strip())
acc=''.join(m.group(1) for m in re.finditer(r'accepted=(\d+)',d))
print('pat',acc)
