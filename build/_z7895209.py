
import io
s=io.open('D:/ninfer-hip-migrate/build/_X1.txt','rb').read().decode('utf-8','replace')
i=s.find('--- finish')
print(repr(s[:900]))
print('...')
print(s[i:i+200] if i>0 else 'NOFINISH')
