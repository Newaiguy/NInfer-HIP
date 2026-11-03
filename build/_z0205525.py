
import io,re
for k in ['lean0','lean1','lean2']:
    s=io.open('D:/ninfer-hip-migrate/build/_LX2_%s.txt'%k,'rb').read().decode('utf-8','replace')
    body=[]
    for ln in s.split('\n'):
        t=ln.replace('\r','')
        if re.match(r'^\s*\[(mini|gguf-dev|attn-route|simt-splits|rmsnorm-ptr|mtp-diag|kvdump|dbg|pdbg)',t): continue
        body.append(t)
    b='\n'.join(body); kk=b.find('--- finish')
    txt=b[:kk].strip().replace('\n',' ')
    print('%s kq=%-5s %r'%(k,'kumquat' in txt.lower(), txt[:200]))
