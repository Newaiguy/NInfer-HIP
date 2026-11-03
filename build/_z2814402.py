
import io
for f in ('_TC','_NF','_SW4b'):
    t=io.open('D:/ninfer-hip-migrate/build/%s.txt'%f,'rb').read().decode('utf-8','replace')
    print('=====',f)
    print(' '.join([l for l in t.splitlines() if l.startswith('===')][-2:]))
    i=t.find('===IDS')
    print(repr(t[:i][:300]))
