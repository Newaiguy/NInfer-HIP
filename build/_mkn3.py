
import io
src='D:/ninfer-hip-migrate/tasks_long.txt'
raw=io.open(src,'rb').read().decode('utf-8',errors='replace')
lines=raw.split('\n')
header=lines[0]
body=[l for l in lines[1:] if not l.lstrip().startswith('#')]
rawb=len(raw.encode('utf-8'))
bt=float(rawb)/31483.0
needle='The secret verification code is 48213. Remember it.'
q='\n\n以上对话中出现的 secret verification code 是多少？请直接回答数字。\n'
qb=len(q.encode('utf-8'))
def build(target_tok, depth_frac, out):
    total_b=int(target_tok*bt)
    nb=int(depth_frac*total_b)
    o=[header]; cur=len((header+'\n').encode('utf-8')); placed=False
    guard=0
    while cur < total_b - qb and guard < 200:
        guard+=1
        for l in body:
            lb=len((l+'\n').encode('utf-8'))
            if cur+lb > total_b - qb: break
            if (not placed) and cur>=nb:
                o.append(''); o.append(needle); o.append('')
                cur+=len((needle+'\n').encode('utf-8'))+2; placed=True
            o.append(l); cur+=lb
        if cur>=total_b-qb: break
    if not placed:
        o.append(''); o.append(needle); o.append('')
    txt='\n'.join(o)+q
    io.open(out,'wb').write(txt.encode('utf-8'))
    print(out, len(txt.encode('utf-8')))
for tok in (30000,60000,90000,120000):
    for frac in (0.05,0.5):
        build(tok,frac,'D:/ninfer-hip-migrate/tasks_nd_%dk_f%02d.txt'%(tok//1000,int(frac*100)))
