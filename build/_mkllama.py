import io,sys
def extract(src,dst):
    raw=open(src,'rb').read().decode('utf-8-sig')
    out=[]
    for ln in raw.splitlines():
        s=ln.rstrip()
        if s.startswith('###ID'): continue
        if s.startswith('#'): continue
        out.append(s)
    txt='\n'.join(out).strip()+'\n'
    open(dst,'w',encoding='utf-8',newline='\n').write(txt)
    print(dst,'chars',len(txt))
extract(r'D:\ninfer-hip-migrate\tasks_fw64k.txt', r'D:\ninfer-hip-migrate\build\p_64k.txt')
extract(r'D:\ninfer-hip-migrate\tasks_true128k.txt', r'D:\ninfer-hip-migrate\build\p_126k.txt')
import os
for f in ['p_ben300.txt']:
    p=os.path.join(r'D:\ninfer-hip-migrate\build',f)
    print(f, os.path.exists(p), os.path.getsize(p) if os.path.exists(p) else -1)