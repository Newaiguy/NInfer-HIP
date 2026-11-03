
import io,re
def rid(t): return t.replace('\r','')
for n in [1,2,3,4,5,6,7,8,9,10,11]:
    L=io.open('D:/ninfer-hip-migrate/build/_LF%d.txt'%n,'rb').read().decode('utf-8','replace')
    i=L.find('generate:'); j=L.find('prompt eval time')
    seg=rid(L[i:j])
    seg=seg.split('\n',2)[-1].replace('\n',' ').strip()
    s=io.open('D:/ninfer-hip-migrate/build/_XF%d.txt'%n,'rb').read().decode('utf-8','replace')
    body=[]
    for ln in s.split('\n'):
        t=rid(ln)
        if re.match(r'^\s*\[(mini|gguf-dev|attn-route|simt-splits|rmsnorm-ptr|mtp-diag|kvdump|dbg|pdbg)',t): continue
        body.append(t)
    b='\n'.join(body); k=b.find('--- finish')
    eb=b[:k].replace('\n',' ').strip()
    pf=re.search(r'prompt=(\d+)',b[k:k+120])
    print('n=%-3s ids=%-4s L:%s' % (n, pf.group(1) if pf else '?', seg[:110]))
    print('        E:%s' % eb[-150:])
