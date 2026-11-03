
import io,re
for n in range(10):
    s=io.open('D:/ninfer-hip-migrate/build/_CG%d.txt'%n,'rb').read().decode('utf-8','replace')
    ids=re.findall(r'\d+',s)
    io.open('D:/ninfer-hip-migrate/build/_CG%d_raw.txt'%n,'wb').write((' '.join(ids)+'\n').encode('utf-8'))
    t=io.open('D:/ninfer-hip-migrate/build/_LG%d.txt'%n,'rb').read().decode('utf-8','replace')
    i=t.find('generate:'); j=t.find('sampling time')
    seg=t[i:j].replace('\r','').split('\n',2)[-1].strip()
    print('n=%d ids=%d LLAMA=%r'%(n,len(ids),seg))
