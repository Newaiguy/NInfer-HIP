
import re
def parse(path):
    s=open(path,'rb').read().decode('utf-16',errors='replace')
    rx_l=re.compile(r'hipLaunchKernel \(\s*[0-9A-Fa-fx]+,\s*\{(\d+),(\d+),(\d+)\},\s*\{(\d+),(\d+),(\d+)\}')
    rx_d=re.compile(r'duration:\s*(\d+)\s*us')
    out=[]; pending=None
    for line in s.splitlines():
        m=rx_l.search(line)
        if m:
            pending=(int(m.group(1)),int(m.group(4))); continue
        if pending and 'Returned hipSuccess' in line:
            d=rx_d.search(line)
            if d: out.append((pending[0],pending[1],int(d.group(1))))
            pending=None
    return out
a=parse(r'D:\ninfer-hip-migrate\build\_trace2_old6.txt')
b=parse(r'D:\ninfer-hip-migrate\build\_trace2_new.txt')
n=min(len(a),len(b))
# focus on last 500 launches (2 decode steps, gen=2)
start=n-500
rows=[]
for i in range(start,n):
    rows.append((i,a[i][0],a[i][1],a[i][2],b[i][2]))
tot_old=sum(r[3] for r in rows); tot_new=sum(r[4] for r in rows)
print('sum last500: old %d us  new %d us  diff %+d us'%(tot_old,tot_new,tot_new-tot_old))
diff=sorted(rows,key=lambda r:-(r[4]-r[3]))
print('worst 15 (new slower):')
for r in diff[:15]:
    print('  idx%d grid%d blk%d  old=%dus new=%dus  %+d'%r)
print('best 10 (new faster):')
for r in sorted(rows,key=lambda r:(r[4]-r[3]))[:10]:
    print('  idx%d grid%d blk%d  old=%dus new=%dus  %+d'%r)
