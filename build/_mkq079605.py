
import io,re
s=io.open('D:/ninfer-hip-migrate/build/_ID3.txt','rb').read().decode('utf-8','replace')
ids=re.findall(r'\d+',s)
print('n ids',len(ids))
io.open('D:/ninfer-hip-migrate/build/_ID3_raw.txt','wb').write((' '.join(ids)+'\n').encode('utf-8'))
t=io.open('D:/ninfer-hip-migrate/build/_LC4.txt','rb').read().decode('utf-8','replace')
i=t.find('prompt eval time')
print(repr(t[max(0,i-600):i]))
