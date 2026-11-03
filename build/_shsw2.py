
import io
for f in ('_SW8','_SW16','_SW24','_SW24b'):
    t=io.open('D:/ninfer-hip-migrate/build/%s.txt'%f,'rb').read().decode('utf-8','replace')
    ls=[l for l in t.splitlines() if l.startswith('===')]
    print('==',f, ls[-1] if ls else '')
    print('   body:', repr(t[t.find('\r\n',10)+2:t.find('===IDS')][:160]))
