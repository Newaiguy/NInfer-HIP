
import io,re
NS=[0,1,2,3,4,6,8,10,14,20]
lines=[]
for n in NS:
    s=io.open('D:/ninfer-hip-migrate/build/_AG%d.txt'%n,'rb').read().decode('utf-8','replace')
    ids=re.findall(r'\d+',s)
    io.open('D:/ninfer-hip-migrate/build/_AG%d_raw.txt'%n,'wb').write((' '.join(ids)+'\n').encode('utf-8'))
    try:
        t=io.open('D:/ninfer-hip-migrate/build/_AL%d.txt'%n,'rb').read().decode('utf-8','replace')
        i=t.find('generate:'); j=t.find('sampling time')
        seg=t[i:j].replace('\r','').split('\n',2)[-1].strip().replace('\n',' ')[:60]
    except Exception as e:
        seg='ERR '+str(e)
    print('n=%-3d ids=%-4d LLAMA=%r'%(n,len(ids),seg))
