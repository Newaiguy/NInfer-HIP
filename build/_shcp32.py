import re
for n in ['_C32_simt.txt','_C32_wmma.txt','_C32_i4w.txt','_L_i4_wmma.txt','_L_i4_simt.txt']:
    p='D:/ninfer-hip-migrate/build/'+n
    try: t=open(p,'r',encoding='utf-8',errors='replace').read()
    except Exception as e: print('=== '+n,'MISSING',e); continue
    ls=t.splitlines()
    keep=[l for l in ls if not re.match(r'^\s*\[(mini|gguf-dev|attn-route|simt-splits|rmsnorm-ptr|mtp-diag|kvdump|dbg|pdbg|addr|simt-dbg|simt-peek)', l)]
    body=chr(10).join(keep).strip()
    fin=[l for l in ls if 'finish=' in l]
    print('=== '+n)
    print(body[:500])
    print('SPEED',(fin[-1] if fin else 'NA'))
    print()