p=r'D:\ninfer-hip-migrate\build\_ksdbg.txt'
t=open(p,encoding='utf-8',errors='replace').read()
print('len',len(t))
import collections
tags=collections.Counter(l.split(']')[0]+']' for l in t.splitlines() if l.startswith('['))
print(tags)
print(chr(10).join([l for l in t.splitlines() if l.startswith('[ksg]')][:6]))