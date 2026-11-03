
import io,re
for k in ['lean0','lean1','lean2']:
    s=io.open('D:/ninfer-hip-migrate/build/_LG2_%s.txt'%k,'rb').read().decode('utf-8','replace')
    ids=re.findall(r'\d+',s)
    io.open('D:/ninfer-hip-migrate/build/_LG2_%s_raw.txt'%k,'wb').write((' '.join(ids)+'\n').encode('utf-8'))
    t=io.open('D:/ninfer-hip-migrate/build/_LL2_%s.txt'%k,'rb').read().decode('utf-8','replace')
    i=t.find('generate:'); j=t.find('sampling time')
    seg=t[i:j].replace('\r','').split('\n',2)[-1].strip().replace('\n',' ')
    print('%s ids=%-4d kq=%-5s %r'%(k,len(ids),'kumquat' in seg.lower(), seg[:140]))
