
import io,re
for f in ('tasks_128k.txt','tasks_prose128k.txt','tasks_prose91k.txt'):
    t=io.open('D:/ninfer-hip-migrate/'+f,encoding='utf-8').read()
    print('==',f,len(t))
    print('REPAIR-1748 in?', 'REPAIR-1748' in t)
    idx=t.find('REPAIR')
    print(' tail repr:', repr(t[-700:]))
