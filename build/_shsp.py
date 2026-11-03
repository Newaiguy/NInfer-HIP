
import re
for f in ['_RM_cp32kbf.txt','_RM_cp32ki4.txt','_RM_ar12k.txt']:
    t=open('D:/ninfer-hip-migrate/build/'+f,'r',encoding='utf-8',errors='replace').read()
    m=re.findall(r'---[^\n]*finish=[^\n]*',t)
    print(f, m[-1] if m else ('EMPTY' if not t else 'running'))
