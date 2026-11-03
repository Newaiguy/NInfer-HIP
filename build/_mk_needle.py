import sys
src='D:/ninfer-hip-migrate/tasks_long.txt'
raw=open(src,'rb').read().decode('utf-8',errors='replace')
lines=raw.split('\n')
header=lines[0]
body=[l for l in lines[1:] if not l.lstrip().startswith('#')]
bt=len(raw.encode('utf-8'))/31483.0
needle='The secret verification code is 48213. Remember it.'
q='\n\n以上对话中出现的 secret verification code 是多少？请直接回答数字。\n'
total_b=int(21500*bt)
for depth in [1000,11000,20000]:
    np_b=int(depth*bt)
    out=[header]
    cur=len((header+'\n').encode('utf-8'))
    placed=False
    for l in body:
        lb=len((l+'\n').encode('utf-8'))
        if cur+lb>total_b: break
        if (not placed) and cur>=np_b:
            out.append('') ; out.append(needle) ; out.append('')
            cur+=len((needle+'\n').encode('utf-8'))+2
            placed=True
        out.append(l)
        cur+=lb
    if not placed:
        out.append(''); out.append(needle); out.append('')
    txt='\n'.join(out)+q
    p='D:/ninfer-hip-migrate/tasks_needle_%dk.txt'%(depth//1000)
    open(p,'wb').write(txt.encode('utf-8'))
    print(p,len(txt.encode('utf-8')))
