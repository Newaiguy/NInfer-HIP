
import io,glob
for f in ('_SW4',):
    t=io.open('D:/ninfer-hip-migrate/build/%s.txt'%f,'rb').read().decode('utf-8','replace')
    print('\n'.join([l for l in t.splitlines() if l.startswith('===')]))
    print(repr(t[:300]))
