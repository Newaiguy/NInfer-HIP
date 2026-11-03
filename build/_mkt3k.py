import io
raw=open(r'D:\ninfer-hip-migrate\tasks_t3k.txt','rb').read().decode('utf-8-sig')
out=[]
for ln in raw.splitlines():
    s=ln.rstrip()
    if s.startswith('###ID'): continue
    if s.startswith('#'): continue
    out.append(s)
txt='\n'.join(out).strip()+'\n'
open(r'D:\ninfer-hip-migrate\build\p_t3k.txt','w',encoding='utf-8',newline='\n').write(txt)
print('chars',len(txt))
