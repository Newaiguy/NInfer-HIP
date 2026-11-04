
import re
def parse(path):
    s=open(path,'rb').read().decode('utf-16',errors='replace')
    launches=[]; allocs=[]
    rx_l=re.compile(r'hipLaunchKernel \(\s*[0-9A-Fa-fx]+,\s*\{(\d+),(\d+),(\d+)\},\s*\{(\d+),(\d+),(\d+)\}')
    rx_d=re.compile(r'duration:\s*(\d+)\s*us')
    rx_a=re.compile(r'(hipMalloc\w*|hipMemcpy\w*|hipMemPool\w*)\s*\(([^)]*)\)')
    pending=None
    for line in s.splitlines():
        m=rx_l.search(line)
        if m:
            pending=(int(m.group(1)),int(m.group(4)))
            continue
        if pending and 'Returned hipSuccess' in line:
            d=rx_d.search(line)
            if d:
                launches.append(pending+(int(d.group(1)),))
            pending=None
            continue
        a=rx_a.search(line)
        if a:
            allocs.append((a.group(1),a.group(2)[:60].replace('\n','')))
    return launches, allocs
la,aa=parse(r'D:\ninfer-hip-migrate\build\_trace2_old6.txt')
lb,ab=parse(r'D:\ninfer-hip-migrate\build\_trace2_new.txt')
print('old launches',len(la),'new',len(lb))
print('old alloc calls',len(aa),'new',len(ab))
import collections
print('OLD alloc kinds',collections.Counter(k for k,_ in aa).most_common(8))
print('NEW alloc kinds',collections.Counter(k for k,_ in ab).most_common(8))
print('---- first 12 OLD allocs ----')
for k,v in aa[:12]: print(' ',k,v)
print('---- first 12 NEW allocs ----')
for k,v in ab[:12]: print(' ',k,v)
# duration totals for decode tail
print('OLD dur sum last 400:',sum(x[2] for x in la[-400:]),'us')
print('NEW dur sum last 400:',sum(x[2] for x in lb[-400:]),'us')
print('OLD dur top:',sorted(((x[2],x[0],x[1]) for x in la[-400:]),reverse=True)[:8])
print('NEW dur top:',sorted(((x[2],x[0],x[1]) for x in lb[-400:]),reverse=True)[:8])
