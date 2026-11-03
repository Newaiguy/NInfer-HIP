
import io,re
for a in [0,1,2,3,4,6,8,12]:
    s=io.open('D:/ninfer-hip-migrate/build/_WX%d.txt'%a,'rb').read().decode('utf-8','replace')
    body=[]
    for ln in s.split('\n'):
        t=ln.replace('\r','')
        if re.match(r'^\s*\[(mini|gguf-dev|attn-route|simt-splits|rmsnorm-ptr|mtp-diag|kvdump|dbg|pdbg)',t): continue
        body.append(t)
    b='\n'.join(body); k=b.find('--- finish')
    print('after=%-3d ENG=%r'%(a, b[:k].strip().replace('\n',' ')[:130]))
