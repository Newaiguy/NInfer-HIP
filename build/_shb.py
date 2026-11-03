
import io
for f in ('_B32a','_B32m'):
    t=io.open('D:/ninfer-hip-migrate/build/%s.txt'%f,'rb').read().decode('utf-8','replace')
    print('===',f)
    print('\n'.join([l for l in t.splitlines() if l.startswith('===')]))
