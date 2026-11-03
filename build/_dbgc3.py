import io
fs=['build/_D1.txt','build/_D2.txt','build/_D3.txt']
L=[]
for f in fs:
    t=io.open(f,'rb').read().decode('utf-8','replace')
    L.append([l for l in t.splitlines() if l.startswith('[dbg]')])
print('counts',[len(x) for x in L])
n=min(len(x) for x in L)
first=-1
for i in range(n):
    if len({x[i] for x in L})>1:
        first=i; break
print('first differing dbg index',first,'of',n)
tgt=first if first>=0 else n
for k,x in enumerate(L):
    lo=max(0,tgt-4); hi=min(len(x),tgt+4)
    print('--- run',k+1)
    for i in range(lo,hi):
        print(('*' if i==tgt else ' '),i,x[i][:180])
