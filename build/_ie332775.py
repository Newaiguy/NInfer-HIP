
import io,re
for n in (0,12,24,36):
    s=io.open('D:/ninfer-hip-migrate/build/_IE%d.txt'%n,'rb').read().decode('utf-8','replace')
    ids=re.findall(r'\d+',s)
    io.open('D:/ninfer-hip-migrate/build/_IE%d_raw.txt'%n,'wb').write((' '.join(ids)+'\n').encode('utf-8'))
    t=io.open('D:/ninfer-hip-migrate/build/_LE%d.txt'%n,'rb').read().decode('utf-8','replace')
    i=t.find('generate:')
    j=t.find('prompt eval time')
    print('== n=%d ids=%d llama:'%(n,len(ids)), repr(t[i:j][:260]))
