
import io
unit="The grass is green. The sky is blue. Water is wet. The sun is bright. "
qs="What is the secret verification code mentioned above? Answer with digits only."
for t in (300,500,1000,2000,4000):
    n=max(1,int(t*1.9/len(unit)))
    filler=unit*n
    out=['###ID cl%d'%t,'',filler,'','The secret verification code is 7391. Remember it.','',qs,'']
    io.open('D:/ninfer-hip-migrate/tasks_cl%d.txt'%t,'wb').write(('\n'.join(out)).encode('utf-8'))
print('ok')
