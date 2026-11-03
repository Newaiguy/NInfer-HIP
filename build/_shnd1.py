
import io
t=io.open('D:/ninfer-hip-migrate/build/_ND30.txt','rb').read().decode('utf-8','replace')
print('\n'.join([l for l in t.splitlines() if l.startswith('===')]))
print(repr(t[:300]))
