
import io
for f in ('_M32k','_M12k'):
    t=io.open('D:/ninfer-hip-migrate/build/%s.txt'%f,'rb').read().decode('utf-8','replace')
    ls=[l for l in t.splitlines() if l.startswith('===') or 'accept' in l.lower() or 'spec' in l.lower()]
    print('=====',f)
    print('\n'.join(ls[:12]))
