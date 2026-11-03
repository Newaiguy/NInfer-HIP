
import io
for f in ('_Q1','_Q2','_Q3'):
    t=io.open('D:/ninfer-hip-migrate/build/%s.txt'%f,'rb').read().decode('utf-8','replace')
    print('=====',f)
    print(repr(t[:400]))
