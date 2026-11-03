
import io
for n in [1,2]:
    s=io.open('D:/ninfer-hip-migrate/build/_XF%d.txt'%n,'rb').read().decode('utf-8','replace')
    print('##### n=%d len=%d'%(n,len(s)))
    print(repr(s[-700:]))
    print()
