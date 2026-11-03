
import io
s=io.open('D:/ninfer-hip-migrate/build/_LC3.txt','rb').read().decode('utf-8','replace')
i=s.find('prompt eval time')
print(repr(s[max(0,i-700):i+400]))
