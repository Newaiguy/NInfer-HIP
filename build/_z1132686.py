
import io,re,os
def cl(p):
    if not os.path.exists(p): return ('<missing>','')
    s=io.open(p,'rb').read().decode('utf-8','replace')
    body=[]
    for ln in s.split('\n'):
        t=ln.replace('\r','')
        if re.match(r'^\s*\[(mini|gguf-dev|attn-route|simt-splits|rmsnorm-ptr|mtp-diag|kvdump|dbg|pdbg|attn-mt)',t): continue
        body.append(t)
    b='\n'.join(body); kk=b.find('---IDS'); kk2=b.find('--- finish')
    e=min([x for x in [kk,kk2,len(b)] if x>=0])
    f=[x for x in b.split('\n') if 'finish=' in x]
    return b[:e].strip().replace('\n',' '), (f[0].strip() if f else '')
for k in ['cp_ft','cp_fr','fn_t','fn_r']:
    for tag in ['C','C0','C1']:
        t,f=cl('D:/ninfer-hip-migrate/build/_%s_%s.txt'%(tag,k))
        print('%-3s %-6s %r'%(tag,k,t[:70]))
    print()
