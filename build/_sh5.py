import sys
for f in ['build/_int4_128k.txt','build/_int4_128k_s8.txt','build/_s8_32k.txt']:
    d=open(f,'rb').read().decode('utf-8',errors='replace')
    print('=====',f)
    for ln in d.splitlines():
        s=ln.strip()
        if 'prompt-meta' in s or 'wmma-fallback' in s or 'attn-route' in s or 'small-t' in s:
            print(s[:220])