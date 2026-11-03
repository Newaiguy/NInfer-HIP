
import io,re
for f in ('_T1','_T2'):
    s=io.open('D:/ninfer-hip-migrate/build/%s.txt'%f,'rb').read().decode('utf-8','replace')
    print('=====',f)
    m=re.search(r'===TASK[^\n]*\n(.*?)\n===IDS',s,re.S)
    r=re.search(r'===REASONING[^\n]*\n(.*?)\n===END',s,re.S)
    e=re.search(r'===END[^\n]*',s)
    print('REASON:',repr((r.group(1) if r else '')[:700]))
    print('BODY  :',repr((m.group(1) if m else s[:200])[:300]))
    print('END   :',(e.group(0) if e else 'NOEND'))
