
import struct
data=open(r'D:\ninfer-hip-migrate\build\dump_ar.bin','rb').read()
off=0;recs=[]
while off+72<=len(data):
    hdr=data[off:off+72]
    tag=hdr[0:15].split(b'\x00')[0].decode('latin1')
    d,layer,t=struct.unpack('<iii',hdr[60:72])
    off+=72; n=d*t*2
    if off+n>len(data): break
    recs.append((tag,layer,d,t)); off+=n
for i,(tag,layer,d,t) in enumerate(recs[:40]):
    print(i,tag,'L%d'%layer,'d=%d t=%d'%(d,t))
print('...')
for i,(tag,layer,d,t) in enumerate(recs):
    if layer==3: print(i,tag,'L%d'%layer,'d=%d t=%d'%(d,t))
