
import io
for f in ('_LC1','_LC2'):
    s=io.open('D:/ninfer-hip-migrate/build/%s.txt'%f,'rb').read().decode('utf-8','replace')
    print('=====',f,len(s))
    print(repr(s[:700]))
