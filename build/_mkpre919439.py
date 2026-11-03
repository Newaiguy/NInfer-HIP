
import io,re
s=io.open('D:/ninfer-hip-migrate/build/_ID1.txt','rb').read().decode('utf-8','replace')
ids=re.findall(r'\d+',s)
print('full',len(ids))
for n in (48,96,144,200):
    io.open('D:/ninfer-hip-migrate/build/_ID_pre%d.txt'%n,'wb').write((' '.join(ids[:n])+'\n').encode('utf-8'))
print('ok')
