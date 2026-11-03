
import io,re
for k in ['cp_t','cp_r','cp_ft','cp_fr','fn_t','fn_r']:
    s=io.open('D:/ninfer-hip-migrate/build/_CX_%s.txt'%k,'rb').read().decode('utf-8','replace')
    body=[]
    for ln in s.split('\n'):
        t=ln.replace('\r','')
        if re.match(r'^\s*\[(mini|gguf-dev|attn-route|simt-splits|rmsnorm-ptr|mtp-diag|kvdump|dbg|pdbg)',t): continue
        body.append(t)
    b='\n'.join(body); kk=b.find('---IDS'); kk2=b.find('--- finish')
    e=min([x for x in [kk,kk2,len(b)] if x>=0])
    t=b[:e].strip().replace('\n',' ')
    f=[x for x in b.split('\n') if 'finish=' in x]
    print('%-6s %r'%(k,t[:100]))
    if f: print('       ',f[0].strip()[:120])
