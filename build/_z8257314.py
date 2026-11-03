
import io,re
for c in (64,128,256,512,1024):
    s=io.open('D:/ninfer-hip-migrate/build/_CK%d.txt'%c,'rb').read().decode('utf-8','replace')
    body=[]
    for ln in s.split('\n'):
        t=ln.replace('\r','')
        if re.match(r'^\s*\[(mini|gguf-dev|attn-route|simt-splits|rmsnorm-ptr|mtp-diag|kvdump|dbg|pdbg)',t): continue
        body.append(t)
    b='\n'.join(body)
    i=b.find('--- finish')
    print('== chunk',c,'|',repr(b[:i].strip()[-320:]) if i>0 else repr(b[-300:]))
    if i>0: print('   ',b[i:i+95].replace('\n',' '))
