import re
for f in ['build/_s8_t500_a.txt','build/_s8_32k.txt']:
    d=open(f,'rb').read().decode('utf-8',errors='replace')
    print('=====',f)
    for ln in d.splitlines():
        s=ln.strip()
        if s.startswith('[') or not s: continue
        print(repr(s)[:600])