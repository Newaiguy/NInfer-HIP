
import io
t=io.open('D:/ninfer-hip-migrate/build/_K128a.txt','rb').read().decode('utf-8','replace')
print(t[:1200])
print('...')
print('\n'.join([l for l in t.splitlines() if l.startswith('===')]))
