
import re, collections
def parse(path):
    s=open(path,'rb').read().decode('utf-16',errors='replace')
    rx=re.compile(r'hipLaunchKernel \(\s*([0-9A-Fa-fx]+),\s*\{(\d+),(\d+),(\d+)\},\s*\{(\d+),(\d+),(\d+)\}')
    return [(int(m.group(2)),int(m.group(5)),m.group(1)) for m in rx.finditer(s)]
a=parse(r'D:\ninfer-hip-migrate\build\_trace2_old6.txt')
b=parse(r'D:\ninfer-hip-migrate\build\_trace2_new.txt')
print('counts',len(a),len(b))
n=min(len(a),len(b))
diff=[(i,a[i][:2],b[i][:2]) for i in range(n) if a[i][:2]!=b[i][:2]]
print('mismatched launches:',len(diff),'of',n)
print('first 40 diffs:',diff[:40])
print('last 40 diffs:',diff[-40:])
# cluster by pair
c=collections.Counter((x[1],x[2]) for x in diff)
for k,v in c.most_common(20): print('old',k[0],'-> new',k[1],'x',v)
