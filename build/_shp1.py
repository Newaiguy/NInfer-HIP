
import io
t=io.open('D:/ninfer-hip-migrate/build/_P1.txt','rb').read().decode('utf-8','replace')
print('\n'.join([l for l in t.splitlines() if l.startswith('===')]))
i=t.find('===BODY')
print(t[:600] if i<0 else t[i:i+600])
