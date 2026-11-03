
import io
t=io.open('D:/ninfer-hip-migrate/build/_Q4.txt','rb').read().decode('utf-8','replace')
print('LEN',len(t))
print(t.replace('\r','')[:2500])
