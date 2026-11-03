
import io
unit="The grass is green. The sky is blue. Water is wet. The sun is bright. "
for t in (1000,2094):
    n=max(1,int(t/len(unit)*1.9))
    filler=unit*n
    out=['###ID gr%d'%t,'',filler,'','What color is the grass? Answer with one word.','']
    io.open('D:/ninfer-hip-migrate/tasks_gr%d.txt'%t,'wb').write(('\n'.join(out)).encode('utf-8'))
print('ok')
