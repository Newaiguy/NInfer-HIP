
import io,re
KS=['cp_t','cp_r','cp_ft','cp_fr','fn_t','fn_r']
for k in KS:
    s=io.open('D:/ninfer-hip-migrate/build/_CG_%s.txt'%k,'rb').read().decode('utf-8','replace')
    ids=re.findall(r'\d+',s)
    io.open('D:/ninfer-hip-migrate/build/_CG_%s_raw.txt'%k,'wb').write((' '.join(ids)+'\n').encode('utf-8'))
    t=io.open('D:/ninfer-hip-migrate/build/_CL_%s.txt'%k,'rb').read().decode('utf-8','replace')
    i=t.find('generate:'); j=t.find('sampling time')
    seg=t[i:j].replace('\r','').split('\n',2)[-1].strip().replace('\n',' ')
    print('%-6s ids=%-4d llama=%r'%(k,len(ids),seg[:110]))
