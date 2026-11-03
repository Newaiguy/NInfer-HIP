import sys
for f in sys.argv[1:]:
    d=open(f,'rb').read().decode('utf-8',errors='replace')
    print('=====',f)
    for ln in d.splitlines():
        s=ln.strip()
        if s.startswith('==='): print(s)