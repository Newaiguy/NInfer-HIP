import sys
f='build/_i4_64k.txt'
d=open(f,'rb').read().decode('utf-8',errors='replace')
n=0
for ln in d.splitlines():
    s=ln.strip()
    if 'attn-route' in s or 'wmma-fallback' in s or 'prompt-meta' in s:
        print(s[:200]); n+=1
print('route_lines',n)
for ln in d.splitlines():
    s=ln.strip()
    if s.startswith('[') or not s or s.startswith('rc='): continue
    print(repr(s)[:300])