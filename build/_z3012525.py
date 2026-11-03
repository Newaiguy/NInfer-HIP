
import io
for f in ('_Q4','_Q5','_Q6'):
    t=io.open('D:/ninfer-hip-migrate/build/%s.txt'%f,'rb').read().decode('utf-8','replace')
    i=t.find('[mini] before-engine')
    print('=====',f,repr(t[:i if i>0 else 300][:600]))
