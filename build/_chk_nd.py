
import io
for f in ('tasks_nd_30k_f05.txt','tasks_nd_60k_f05.txt'):
    t=io.open('D:/ninfer-hip-migrate/'+f,encoding='utf-8').read()
    i=t.find('48213')
    print(f,'len',len(t),'needle idx',i,'pos pct',round(100*i/len(t),2))
    print('  ctx:',repr(t[max(0,i-200):i+220]))
