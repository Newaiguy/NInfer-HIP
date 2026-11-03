
import io,re
for n in [0,2,4,8,16,24]:
    s=io.open('D:/ninfer-hip-migrate/build/_RX%d.txt'%n,'rb').read().decode('utf-8','replace')
    body=[]
    for ln in s.split('\n'):
        t=ln.replace('\r','')
        if re.match(r'^\s*\[(mini|gguf-dev|attn-route|simt-splits|rmsnorm-ptr|mtp-diag|kvdump|dbg|pdbg)',t): continue
        body.append(t)
    b='\n'.join(body); k=b.find('--- finish')
    print('n=%-3d ENG=%r'%(n, b[:k].strip().replace('\n',' ')[:150]))
    print('        ',b[k:k+80].replace('\n',' ') if k>0 else '')
