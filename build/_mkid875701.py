
import io,re
s=io.open('D:/ninfer-hip-migrate/build/_ID1.txt','rb').read().decode('utf-8','replace')
ids=re.findall(r'\d+',s)
print('n ids',len(ids))
io.open('D:/ninfer-hip-migrate/build/_ID1_raw.txt','wb').write((' '.join(ids)+'\n').encode('utf-8'))
