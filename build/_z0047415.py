
import io,re
for v in 'ABCDE':
    s=io.open('D:/ninfer-hip-migrate/build/_UX%s.txt'%v,'rb').read().decode('utf-8','replace')
    body=[]
    for ln in s.split('\n'):
        t=ln.replace('\r','')
        if re.match(r'^\s*\[(mini|gguf-dev|attn-route|simt-splits|rmsnorm-ptr|mtp-diag|kvdump|dbg|pdbg)',t): continue
        body.append(t)
    b='\n'.join(body); k=b.find('--- finish')
    txt=b[:k].strip().replace('\n',' ')
    print('%s kq=%-5s %r'%(v,'kumquat' in txt.lower(), txt[:170]))
