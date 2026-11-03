
import io,re
src=io.open('D:/ninfer-hip-migrate/tasks_long.txt','rb').read().decode('utf-8')
lines=[l for l in src.split('\n') if l.strip() and not l.startswith('#')]
txt='\n'.join(lines)
txt=re.sub(r'[0-9]','',txt)
q="The secret verification code is 7391. Remember it. What is the secret verification code? Answer with digits only."
for t in (150,400,800,1600):
    chars=int(t*1.9)
    seg=txt[:chars]
    cut=seg.rfind('\n')
    if cut>0: seg=seg[:cut]
    out=['###ID pr%d'%t,'',seg,'',q,'']
    io.open('D:/ninfer-hip-migrate/tasks_pr%d.txt'%t,'wb').write(('\n'.join(out)).encode('utf-8'))
print('ok')
