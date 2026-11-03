
import io
s=io.open('D:/ninfer-hip-migrate/build/_LC2.txt','rb').read().decode('utf-8','replace')
print(len(s))
print(repr(s[:1800]))
