import re, sys, collections
LB = re.compile(r'hipLaunchKernel \( (?:0x)?[0-9A-Fa-f]+, \{\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*\}, \{\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)')
DU = re.compile(r'duration: (\d+) us')
def parse(path):
    out=[]; cur=None
    for line in open(path,'r',encoding='utf-16',errors='replace'):
        m=LB.search(line)
        if m:
            v=[int(x) for x in m.groups()]; cur=(v[0],v[1],v[3],v[4]); continue
        m=DU.search(line)
        if m and cur is not None:
            out.append((cur[0],cur[1],cur[2],int(m.group(1)))); cur=None
    return out
A=parse(sys.argv[1]); B=parse(sys.argv[2])
print('lens',len(A),len(B))
mis=[i for i in range(min(len(A),len(B))) if A[i][:3]!=B[i][:3]]
print('mismatch count',len(mis))
for i in mis[:12]:
    print(i,'old6',A[i],'cur',B[i])
if mis:
    print('first',mis[0],'last',mis[-1])
    d=collections.Counter()
    for i in mis: d[(A[i][0],A[i][2],B[i][0],B[i][2])]+=1
    for k,v in d.most_common(8): print('map old(g%d,b%d) -> cur(g%d,b%d) x%d'%(k[0],k[1],k[2],k[3],v))
