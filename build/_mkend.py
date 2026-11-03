
import io
src=io.open('D:/ninfer-hip-migrate/tasks_long.txt','rb').read().decode('utf-8')
lines=src.split('\n')
body=[l for l in lines if l.strip() and not l.startswith('#')]
txt='\n'.join(body)
# build targets: approximate 1.9 chars per token
targets=[400,900,1300,2000,4000]
for t in targets:
    chars=int(t*1.9)
    seg=txt[:chars]
    # cut at last newline to avoid mid-sentence weirdness
    cut=seg.rfind('\n')
    if cut>0: seg=seg[:cut]
    out=['###ID end%d'%t,'',seg,'','The secret verification code is 7391. Remember it.','',
         '以上对话中出现的 secret verification code 是多少？请直接回答数字。','']
    io.open('D:/ninfer-hip-migrate/tasks_end%d.txt'%t,'wb').write(('\n'.join(out)).encode('utf-8'))
print('ok')
