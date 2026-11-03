import re
p=r'D:\ninfer-hip-migrate\build\_poem.txt'
t=open(p,encoding='utf-8',errors='replace').read()
print('len',len(t))
for m in re.finditer(r'===.*===',t):
    print('marker',m.group(0),'at',m.start())
i=t.find('</think>'); print('</think> idx',i)
print('head 300:',repr(t[:300]))
print('tail 500:',repr(t[-500:]))