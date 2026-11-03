
import io,sys
def lines(p):
    t=io.open(p,'rb').read().decode('utf-8','replace')
    return t.splitlines()
A=lines('D:/ninfer-hip-migrate/build/_R1.txt'); B=lines('D:/ninfer-hip-migrate/build/_R2.txt'); C=lines('D:/ninfer-hip-migrate/build/_R3.txt')
print('sizes',len(A),len(B),len(C))
ids=[l for l in A if l.startswith('===IDS')]
print([l for l in A if l.startswith('===IDS') or l.startswith('===END')][:2])
ia=[l for l in A if 'IDS' in l]; ib=[l for l in B if 'IDS' in l]; ic=[l for l in C if 'IDS' in l]
print('IDS identical A==B:', ia==ib, ' A==C:', ia==ic)
for name,f in (('A',ia),('B',ib),('C',ic)):
    print(name, f[:1])
# also compare full body blocks
def body(L):
    try:
        i=[k for k,l in enumerate(L) if l.startswith('===BODY')][0]
    except IndexError:
        return None
    return L[i:]
for pair,(x,y) in (('AB',(A,B)),('AC',(A,C))):
    bx,by=body(x),body(y)
    print(pair,'body equal', bx==by, (bx[0] if bx else None))
    if bx and by and bx!=by:
        for k in range(min(len(bx),len(by))):
            if bx[k]!=by[k]:
                print(' first body diff at',k,repr(bx[k])[:120],'||',repr(by[k])[:120]); break
