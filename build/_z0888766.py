
import io,re
for w in ['kumquat','pineapple','zephyr','tangerine']:
    s=io.open('D:/ninfer-hip-migrate/build/_WG_%s.txt'%w,'rb').read().decode('utf-8','replace')
    ids=re.findall(r'\d+',s)
    io.open('D:/ninfer-hip-migrate/build/_WG_%s_raw.txt'%w,'wb').write((' '.join(ids)+'\n').encode('utf-8'))
    t=io.open('D:/ninfer-hip-migrate/build/_WL_%s.txt'%w,'rb').read().decode('utf-8','replace')
    i=t.find('generate:'); j=t.find('sampling time')
    seg=t[i:j].replace('\r','').split('\n',2)[-1].strip().replace('\n',' ')
    print('%-10s ids=%-4d llama=%r'%(w,len(ids),seg[:80]))
