
import io,re
for n in (0,12,24,36):
    s=io.open('D:/ninfer-hip-migrate/build/_XE%d.txt'%n,'rb').read().decode('utf-8','replace')
    body=[]
    for ln in s.split('\n'):
        t=ln.replace('\r','')
        if re.match(r'^\s*\[(mini|gguf-dev|attn-route|simt-splits|rmsnorm-ptr|mtp-diag|kvdump|dbg|pdbg)',t): continue
        body.append(t)
    b='\n'.join(body)
    i=b.find('--- finish')
    print('== n',n,'|',repr(b[:i].strip()[-300:]) if i>0 else repr(b[-260:]))
    if i>0: print('   ',b[i:i+90].replace('\n',' '))
