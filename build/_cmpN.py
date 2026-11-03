import io,sys
def load(f):
    t=io.open(f,'rb').read().decode('utf-8','replace')
    return [l for l in t.splitlines() if l.startswith('[dbg]')]
pairs=[('build/_de_blk_a.txt','build/_de_blk_b.txt'),('build/_de_ser_a.txt','build/_de_ser_b.txt'),('build/_dt_a.txt','build/_dt_b.txt'),('build/_dl_a.txt','build/_dl_b.txt'),('build/_dq_a.txt','build/_dq_b.txt')]
for a,b in pairs:
    A=load(a); B=load(b)
    n=min(len(A),len(B)); first=-1
    for i in range(n):
        if A[i]!=B[i]: first=i; break
    print('==',a.split('/')[-1],len(A),'vs',len(B),'first_diff',first,'of',n)
    if first>=0:
        t=max(0,first-2)
        for i in range(t,min(n,first+2)):
            print('   A',i,A[i][:150]); print('   B',i,B[i][:150])
