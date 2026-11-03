
import io
for f in ('_ID1','_ID2'):
    s=io.open('D:/ninfer-hip-migrate/build/%s.txt'%f,'rb').read().decode('utf-8','replace')
    print('=====',f,len(s)); print(s[:400])
