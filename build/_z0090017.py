
import io,re
s=io.open('D:/ninfer-hip-migrate/build/_KQ_tasks.txt','rb').read().decode('utf-8','replace')
body=[]
for ln in s.split('\n'):
    t=ln.replace('\r','')
    if re.match(r'^\s*\[(mini|gguf-dev|attn-route|simt-splits|rmsnorm-ptr|mtp-diag|kvdump|dbg|pdbg)',t): continue
    body.append(t)
b='\n'.join(body)
print('kq=', 'kumquat' in b.lower())
print(b[:1800])
