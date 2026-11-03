
import io,re,os
def cl(p):
    if not os.path.exists(p): return '<missing>'
    s=io.open(p,'rb').read().decode('utf-8','replace')
    body=[]
    for ln in s.split('\n'):
        t=ln.replace('\r','')
        if re.match(r'^\s*\[(mini|gguf-dev|attn-route|simt-splits|rmsnorm-ptr|mtp-diag|kvdump|dbg|pdbg)',t): continue
        body.append(t)
    b='\n'.join(body); kk=b.find('---IDS'); kk2=b.find('--- finish')
    e=min([x for x in [kk,kk2,len(b)] if x>=0])
    return b[:e].strip().replace('\n',' ')
for w in ['kumquat','pineapple','zephyr','tangerine']:
    print('%-10s WMMA=1 %r'%(w,cl('D:/ninfer-hip-migrate/build/_WX_%s.txt'%w)[:60]))
    print('%-10s WMMA=0 %r'%(w,cl('D:/ninfer-hip-migrate/build/_WV_%s.txt'%w)[:60]))
