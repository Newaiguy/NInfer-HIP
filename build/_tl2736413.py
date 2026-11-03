
import io
for a in [0,1,2,3,4,6,8,12]:
    t=io.open('D:/ninfer-hip-migrate/build/_TL%d.txt'%a,'rb').read().decode('utf-8','replace')
    i=t.find('generate:'); j=t.find('sampling time')
    seg=t[i:j].replace('\r','').split('\n',2)[-1].strip().replace('\n',' ')
    print('after=%-3d has_kumquat=%-5s %r'%(a, 'kumquat' in seg.lower(), seg[:260]))
    print()
