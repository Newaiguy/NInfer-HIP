
import io
for n in (48,96,144,200):
    s=io.open('D:/ninfer-hip-migrate/build/_Y%d.txt'%n,'rb').read().decode('utf-8','replace')
    i=s.find('[mini] before-engine')
    print('== N=%d'%n, repr(s[:i if i>0 else 200][:260]))
