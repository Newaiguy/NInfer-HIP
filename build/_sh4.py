import sys
for f in ['build/_int4_128k.txt','build/_int4_128k_s8.txt']:
    d=open(f,'rb').read().decode('utf-8',errors='replace')
    print('=====',f)
    for ln in d.splitlines():
        s=ln.strip()
        if s.startswith('[') or not s or s.startswith('rc='): continue
        print(repr(s)[:400])