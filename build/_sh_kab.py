import re
def show(name):
    p='D:/ninfer-hip-migrate/build/'+name
    t=open(p,'r',encoding='utf-8',errors='replace').read()
    ls=t.splitlines()
    keep=[l for l in ls if not re.match(r'^\s*\[(mini|gguf-dev|attn-route|simt-splits|rmsnorm-ptr|mtp-diag|kvdump|dbg|pdbg|addr|simt-dbg|simt-peek)', l)]
    body=chr(10).join(keep)
    fin=[l for l in ls if 'finish=' in l]
    print('=== '+name)
    print(body.strip()[:600])
    print('SPEED', fin[-1] if fin else 'NA')
for n in ['_S_simt_cp.txt','_S_wmma_cp.txt','_S_smt_cp.txt','_S_simt_fn.txt','_S_wmma_fn.txt','_S_smt_fn.txt']:
    show(n)