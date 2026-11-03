
import io
src='D:/ninfer-hip-migrate/tasks_long.txt'
raw=io.open(src,'rb').read().decode('utf-8',errors='replace')
lines=raw.split('\n')
header=lines[0]
body=[l for l in lines[1:] if not l.lstrip().startswith('#')]
bt=float(len(raw.encode('utf-8')))/31483.0
needle='The secret verification code is 48213. Remember it.'
q='\n\n以上对话中出现的 secret verification code 是多少？请直接回答数字。\n'
qb=len(q.encode('utf-8'))
def build(target_tok, frac, out):
    total_b=int(target_tok*bt); nb=int(frac*total_b)
    o=[header]; cur=len((header+'\n').encode('utf-8')); placed=False; guard=0
    while cur < total_b - qb and guard < 300:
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
    io.open(out,'wb').write(('\n'.join(o)+q).encode('utf-8'))
    print(out)
for tok in (4000,8000,16000,24000):
    build(tok,0.05,'D:/ninfer-hip-migrate/tasks_sw_%dk.txt'%(tok//1000))
