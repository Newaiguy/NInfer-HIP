
import io
for f in ('_P2','_P3'):
    t=io.open('D:/ninfer-hip-migrate/build/%s.txt'%f,'rb').read().decode('utf-8','replace')
    print('=====',f)
    print('\n'.join([l for l in t.splitlines() if l.startswith('===')]))
    i=t.find('===BODY')
    print(repr(t[:700]))
