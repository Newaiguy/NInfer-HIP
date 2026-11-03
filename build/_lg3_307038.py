
import io,re
for a in [0,1,2,4,8,16]:
    s=io.open('D:/ninfer-hip-migrate/build/_OG%d.txt'%a,'rb').read().decode('utf-8','replace')
    ids=re.findall(r'\d+',s)
    io.open('D:/ninfer-hip-migrate/build/_OG%d_raw.txt'%a,'wb').write((' '.join(ids)+'\n').encode('utf-8'))
    t=io.open('D:/ninfer-hip-migrate/build/_OL%d.txt'%a,'rb').read().decode('utf-8','replace')
    i=t.find('generate:'); j=t.find('sampling time')
    seg=t[i:j].replace('\r','').split('\n',2)[-1].strip().replace('\n',' ')
    print('a=%-2d ids=%-4d llama=%r'%(a,len(ids),seg[:90]))
