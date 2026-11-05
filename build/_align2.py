import re, sys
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
n=min(len(A),len(B))
mis=[i for i in range(n) if A[i][:3]!=B[i][:3]]
tm_a=sum(A[i][3] for i in mis); tm_b=sum(B[i][3] for i in mis)
ok=[i for i in range(n) if A[i][:3]==B[i][:3]]
to_a=sum(A[i][3] for i in ok); to_b=sum(B[i][3] for i in ok)
print('MISMATCH n=%d  old6=%d us  cur=%d us  delta=%+d' % (len(mis), tm_a, tm_b, tm_b-tm_a))
print('MATCH    n=%d  old6=%d us  cur=%d us  delta=%+d' % (len(ok), to_a, to_b, to_b-to_a))
print('ALL      old6=%d  cur=%d  delta=%+d' % (tm_a+to_a, tm_b+to_b, tm_b+tm_a and (tm_b+to_b)-(tm_a+to_a)))
# biggest single deltas
d=sorted(mis, key=lambda i: B[i][3]-A[i][3])
print('worst for cur:')
for i in d[-6:]: print(' ',i,A[i],B[i])
print('best for cur:')
for i in d[:6]: print(' ',i,A[i],B[i])
