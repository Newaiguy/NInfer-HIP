
import io,re
AFTER=[0,1,2,3,4,6,8,12]
for a in AFTER:
    s=io.open('D:/ninfer-hip-migrate/build/_WG%d.txt'%a,'rb').read().decode('utf-8','replace')
    ids=re.findall(r'\d+',s)
    io.open('D:/ninfer-hip-migrate/build/_WG%d_raw.txt'%a,'wb').write((' '.join(ids)+'\n').encode('utf-8'))
    t=io.open('D:/ninfer-hip-migrate/build/_WL%d.txt'%a,'rb').read().decode('utf-8','replace')
    i=t.find('generate:'); j=t.find('sampling time')
    seg=t[i:j].replace('\r','').split('\n',2)[-1].strip().replace('\n',' ')[:70]
    print('after=%-3d ids=%-4d LLAMA=%r'%(a,len(ids),seg))
