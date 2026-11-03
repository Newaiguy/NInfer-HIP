
import io,re
t=io.open('D:/ninfer-hip-migrate/build/_K128m.txt','rb').read().decode('utf-8','replace')
print('\n'.join([l for l in t.splitlines() if l.startswith('===')]))
L=[l for l in t.splitlines() if l.startswith('[mtp-diag]')]
acc=sum(int(re.search(r'accepted=(\d+)',l).group(1)) for l in L)
print('rounds',len(L),'accepted',acc)
print(t[:300])
