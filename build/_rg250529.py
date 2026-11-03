
import io,re
NS=[0,2,4,8,16,24]
for n in NS:
    s=io.open('D:/ninfer-hip-migrate/build/_RG%d.txt'%n,'rb').read().decode('utf-8','replace')
    ids=re.findall(r'\d+',s)
    io.open('D:/ninfer-hip-migrate/build/_RG%d_raw.txt'%n,'wb').write((' '.join(ids)+'\n').encode('utf-8'))
    t=io.open('D:/ninfer-hip-migrate/build/_RL%d.txt'%n,'rb').read().decode('utf-8','replace')
    i=t.find('generate:'); j=t.find('sampling time')
    seg=t[i:j].replace('\r','').split('\n',2)[-1].strip().replace('\n',' ')[:90]
    print('n=%-3d ids=%-4d LLAMA=%r'%(n,len(ids),seg))
