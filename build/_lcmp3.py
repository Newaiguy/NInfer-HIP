
import struct,array,collections
def load(path):
    recs=[]; f=open(path,'rb')
    while True:
        h=f.read(72)
        if len(h)<72: break
        tag=h[:15].split(b'\x00')[0].decode(); d,layer,t=struct.unpack('<iii',h[60:72])
        buf=f.read(d*t*2)
        if len(buf)<d*t*2: break
        recs.append((tag,layer,d,t,buf))
    return recs
def rep(A,B,label):
    print('==',label,'recs',len(A),len(B))
    for i,(a,b) in enumerate(zip(A,B)):
        if a[4]!=b[4]:
            na=array.array('H'); na.frombytes(a[4]); nb=array.array('H'); nb.frombytes(b[4])
            cols=collections.Counter(j//a[2] for j in range(len(na)) if na[j]!=nb[j])
            print(i,a[0],'L%d'%a[1],'t=%d'%a[3],'ndiff',sum(cols.values()),'cols',dict(sorted(cols.items())))
A=load('D:/ninfer-hip-migrate/build/_LA.bin'); B=load('D:/ninfer-hip-migrate/build/_LB.bin'); C=load('D:/ninfer-hip-migrate/build/_LC.bin')
rep(A,B,'A vs B'); rep(A,C,'A vs C'); rep(B,C,'B vs C')
