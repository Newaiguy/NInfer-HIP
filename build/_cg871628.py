
import io,re
ok=True
for n in range(6):
    try:
        s=io.open('D:/ninfer-hip-migrate/build/_CG%d.txt'%n,'rb').read().decode('utf-8','replace')
    except Exception as e:
        print('missing',n,e); ok=False; continue
    ids=re.findall(r'\d+',s)
    io.open('D:/ninfer-hip-migrate/build/_CG%d_raw.txt'%n,'wb').write((' '.join(ids)+'\n').encode('utf-8'))
    print(n,len(ids))
print('ok',ok)
