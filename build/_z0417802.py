
import io,re
for a in [0,1,2,4,8,16]:
    s=io.open('D:/ninfer-hip-migrate/build/_OX%d.txt'%a,'rb').read().decode('utf-8','replace')
    body=[]
    for ln in s.split('\n'):
        t=ln.replace('\r','')
        if re.match(r'^\s*\[(mini|gguf-dev|attn-route|simt-splits|rmsnorm-ptr|mtp-diag|kvdump|dbg|pdbg)',t): continue
        body.append(t)
    b='\n'.join(body)
    kk=b.find('--- finish'); kk2=b.find('---IDS')
    end=kk if kk>=0 else len(b)
    if kk2>0 and kk2<end: end=kk2
    txt=b[:end].strip().replace('\n',' ')
    fin=[x for x in b.split('\n') if 'finish=' in x or 'IDS' in x]
    print('a=%-2d kq=%-5s %r'%(a,'kumquat' in txt.lower(),txt[:110]))
    for f in fin[:2]: print('     ',f.strip()[:220])
