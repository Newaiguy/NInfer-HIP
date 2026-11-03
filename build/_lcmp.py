
import struct, sys, array
def load(path):
    recs=[]; f=open(path,'rb')
    while True:
        h=f.read(72)
        if len(h)<72: break
        tag=h[:15].split(b'\x00')[0].decode()
        d,layer,t=struct.unpack('<iii',h[60:72])
        n=d*t
        buf=f.read(n*2)
        if len(buf)<n*2: break
        recs.append((tag,layer,d,t,buf))
    return recs
A=load('D:/ninfer-hip-migrate/build/_LA.bin')
B=load('D:/ninfer-hip-migrate/build/_LB.bin')
print('recs',len(A),len(B))
first=None
for i,(a,b) in enumerate(zip(A,B)):
    if a[4]!=b[4]:
        first=i; break
print('first differing record index',first)
if first is None:
    print('IDENTICAL')
else:
    for i in range(max(0,first-6),min(len(A),first+3)):
        ta,la,da,tta,ba=A[i]; tb,lb,db,ttb,bb=B[i]
        na=array.array('H'); na.frombytes(ba)
        nb=array.array('H'); nb.frombytes(bb)
        diffs=[j for j in range(len(na)) if na[j]!=nb[j]]
        print(i,ta,'L%d'%la,'d=%d t=%d'%(da,tta),'ndiff',len(diffs), 'maxidx', diffs[:5])
