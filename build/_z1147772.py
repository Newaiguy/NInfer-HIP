
import io,re,os
def st(p):
    s=io.open(p,'rb').read().decode('utf-8','replace')
    f=[x.strip() for x in s.split('\n') if 'finish=' in x]
    r=[x.strip() for x in s.split('\n') if 'attn-route' in x]
    return (f[0][:110] if f else '<none>'), (r[0][:80] if r else '')
for k in ['cp_ft','cp_fr','fn_t','fn_r']:
    for tag in ['C0','C1']:
        f,r=st('D:/ninfer-hip-migrate/build/_%s_%s.txt'%(tag,k))
        print('%-3s %-6s %s'%(tag,k,f))
