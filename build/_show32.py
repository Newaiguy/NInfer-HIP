
import io
t=io.open('D:/ninfer-hip-migrate/build/_R32k.txt','rb').read().decode('utf-8','replace')
print(len(t))
print(t[-2500:])
