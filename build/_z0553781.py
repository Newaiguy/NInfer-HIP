
import io,re
def cl(p):
    s=io.open(p,'rb').read().decode('utf-8','replace')
    body=[]
    for ln in s.split('\n'):
        t=ln.replace('\r','')
        if re.match(r'^\s*\[(mini|gguf-dev|attn-route|simt-splits|rmsnorm-ptr|mtp-diag|kvdump|dbg|pdbg)',t): continue
        body.append(t)
    b='\n'.join(body); kk=b.find('---IDS'); kk2=b.find('--- finish')
    e=min([x for x in [kk,kk2,len(b)] if x>=0])
    return b[:e].strip().replace('\n',' '), b[e:e+260].replace('\n',' ')
for i in [1,2,3]:
    t,f=cl('D:/ninfer-hip-migrate/build/_OD%d.txt'%i)
    print('OD%d %r | %s'%(i,t[:80],f[:120]))
