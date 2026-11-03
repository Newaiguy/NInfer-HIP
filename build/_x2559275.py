
import io,re
ns=[1,2,3,4,5,6,7,8,9,10,11]
for n in ns:
    s=io.open('D:/ninfer-hip-migrate/build/_IF%d.txt'%n,'rb').read().decode('utf-8','replace')
    ids=re.findall(r'\d+',s)
    io.open('D:/ninfer-hip-migrate/build/_IF%d_raw.txt'%n,'wb').write((' '.join(ids)+'\n').encode('utf-8'))
    t=io.open('D:/ninfer-hip-migrate/build/_LF%d.txt'%n,'rb').read().decode('utf-8','replace')
    i=t.find('</think>')
    j=t.find('prompt eval time')
    k=t.rfind('<think>',0,i) if i>0 else -1
    print('n=%d ids=%d llama_tail=%r'%(n,len(ids), t[k:j].replace('\r','').strip()[-90:] if k>0 else t[i:j][-90:]))
