import os
p=r'D:\ninfer-hip-migrate\build\_llthink.txt'
print('exists',os.path.isfile(p), os.path.getsize(p) if os.path.isfile(p) else 0)
if os.path.isfile(p):
    t=open(p,encoding='utf-8',errors='replace').read()
    print('chars',len(t))
    print('has </think>:', '</think>' in t, '|<think>:', '<think>' in t)
    print('--- head 400 ---'); print(t[:400])
    print('--- tail 600 ---'); print(t[-600:])