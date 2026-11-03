
import re
for f in ['_XC_16ke.txt','_XC_16km.txt','_XC_8km.txt']:
    p='D:/ninfer-hip-migrate/build/'+f
    t=open(p,'r',encoding='utf-8',errors='replace').read()
    lines=t.splitlines()
    worst=[l for l in lines if 'worst=' in l]
    calls=[l for l in lines if 'call=' in l]
    heads_worst=max((float(re.search(r'worst=([-0-9.eE+]+)',l).group(1)) for l in worst),default=None)
    bad=set(re.findall(r'bad_heads=(\d+)',t))
    m=re.search(r'--- finish=.*',t)
    task=t[t.find('===TASK'):t.find('===IDS')] if '===TASK' in t else ''
    print('=====',f,'| xchk lines',len(calls),'worst calls',len(worst),'max worst',heads_worst,'bad',bad)
    print('  out:',task.strip().replace(chr(10),' ')[:180])
    print('  spd:',m.group(0) if m else 'n/a')
    if worst: print('  first:',worst[0][:160]); print('  last :',worst[-1][:160])
