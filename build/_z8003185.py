
import io,re
def clean(s):
    out=[]
    for ln in s.split('\n'):
        t=ln.replace('\r','')
        if re.match(r'^\s*\[(mini|gguf-dev|attn-route|simt-splits|rmsnorm-ptr|mtp-diag|kvdump|dbg|pdbg)',t): continue
        out.append(t)
    return '\n'.join(out)
for n in (48,96,144,200):
    s=io.open('D:/ninfer-hip-migrate/build/_Y%d.txt'%n,'rb').read().decode('utf-8','replace')
    c=clean(s)
    i=c.find('--- finish')
    body=c[:i] if i>0 else c
    print('== N=%d'%n, repr(body.strip()[-500:]))
    if i>0: print('   ',c[i:i+90].replace('\n',' '))
