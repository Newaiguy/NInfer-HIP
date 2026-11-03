import struct
D=256
p='D:/ninfer-hip-migrate/build/_pza_0.bin'
b=open(p,'rb').read()
acc=b[7680:7680+960*256*4]
import array
a=array.array('f'); a.frombytes(acc)
def slab(s):
    o=a[s*256:(s+1)*256]
    return o
# check 32-periodicity: value[d] == value[d%32]?
bad=0; tot=0; rep=0
for s in range(216):
    o=slab(s)
    tot+=1
    same=all(abs(o[d]-o[d%32])<1e-9 for d in range(32,256))
    if same: rep+=1
print('slabs',tot,'32-periodic(replicated)=',rep)
o=slab(0)
print('slab0 first16',[round(x,5) for x in o[:16]])
print('slab0 d32..47  ',[round(x,5) for x in o[32:48]])
print('slab0 allzero',all(x==0.0 for x in o))
o6=slab(6)
print('slab6 first8',[round(x,5) for x in o6[:8]])
print('slab6 32+ first8',[round(x,5) for x in o6[32:40]])
