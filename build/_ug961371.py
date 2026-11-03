
import io,re
for v in 'ABCDE':
    s=io.open('D:/ninfer-hip-migrate/build/_UG%s.txt'%v,'rb').read().decode('utf-8','replace')
    ids=re.findall(r'\d+',s)
    io.open('D:/ninfer-hip-migrate/build/_UG%s_raw.txt'%v,'wb').write((' '.join(ids)+'\n').encode('utf-8'))
    t=io.open('D:/ninfer-hip-migrate/build/_UL%s.txt'%v,'rb').read().decode('utf-8','replace')
    i=t.find('generate:'); j=t.find('sampling time')
    seg=t[i:j].replace('\r','').split('\n',2)[-1].strip().replace('\n',' ')
    print('%s ids=%-4d kq=%-5s %r'%(v,len(ids),'kumquat' in seg.lower(), seg[:150]))
