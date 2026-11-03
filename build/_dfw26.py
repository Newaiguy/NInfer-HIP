p=r'D:\ninfer-hip-migrate\build\_kd2.txt'
t=open(p,encoding='utf-8',errors='replace').read()
ls=[l for l in t.splitlines() if l.startswith('[ksg]')]
import re
rows=[]
for i,l in enumerate(ls):
    m=re.search(r'blk=(\d+) g=(\d+) tb=(\w+) bb=(\w+) ts=(\S+) bs=(\S+) ga0=(\S+) ga1=(\S+) ga2=(\S+) ga3=(\S+)',l)
    if not m: continue
    rows.append((i,int(m.group(1)),int(m.group(2)),m.group(5),float(m.group(7)),float(m.group(9))))
bad=[r for r in rows if abs(r[4])>1e6 or abs(r[5])>1e6]
print('total',len(rows),'bad',len(bad))
print('bad idx list',[(r[0],r[1],r[2]) for r in bad])
print('bad by blk', {b:sum(1 for r in bad if r[1]==b) for b in (0,320)})
print('launches:', len(rows)//10)
for r in rows[:12]: print(r[0],'blk',r[1],'g',r[2],'ts',r[3],'ga0',r[4],'ga2',r[5])