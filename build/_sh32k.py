import re
def show(name):
    p='D:/ninfer-hip-migrate/build/'+name
    t=open(p,'r',encoding='utf-8',errors='replace').read()
    ls=t.splitlines()
    keep=[l for l in ls if not re.match(r'^\s*\[(mini|gguf-dev|attn-route|simt-splits|rmsnorm-ptr|mtp-diag|kvdump|dbg|pdbg|addr|simt-dbg|simt-peek)', l)]
    body=chr(10).join(keep).strip()
    fin=[l for l in ls if 'finish=' in l]
    print('=== '+name)
    print(body[:800])
    print('SPEED', (fin[-1] if fin else 'NA'))
    print()
for n in ['_L_bf_simt.txt','_L_bf_wmma.txt','_L_i4_wmma.txt','_L_i4_simt.txt']:
    show(n)