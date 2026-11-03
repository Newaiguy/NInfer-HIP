
import re
d=open(r'D:/ninfer-hip-migrate/build/_orcloop2.txt','rb').read().decode('utf-8','replace')
rows=[]
for l in d.splitlines():
    m=re.match(r'\[mtp-oracle-loop\] col=(\d+) embed=(-?\d+) got=(-?\d+) want=(-?\d+) (HIT|MISS)',l)
    if m: rows.append((int(m.group(1)),int(m.group(2)),int(m.group(3)),int(m.group(4)),m.group(5)=='HIT'))
print('samples',len(rows),'hits',sum(r[4] for r in rows), 'rate %.1f%%'%(100*sum(r[4] for r in rows)/len(rows)))
# group by chunk: cols within same 1024 block
from collections import defaultdict
g=defaultdict(list)
for c,e,got,w,h in rows: g[c//1024].append((c,h))
for k in sorted(g):
    v=g[k]; print('block',k,'n',len(v),'hits',sum(x[1] for x in v),'%.0f%%'%(100*sum(x[1] for x in v)/len(v)), 'colrange',min(x[0] for x in v),max(x[0] for x in v))
# top predicted tokens
from collections import Counter
print('top got', Counter(r[2] for r in rows).most_common(8))
print('top want', Counter(r[3] for r in rows).most_common(8))
