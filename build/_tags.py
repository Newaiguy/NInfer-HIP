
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
print('recs',len(recs))
seen=[]
for tag,layer,d,t in recs:
    k=(tag,t)
    if k not in seen: seen.append(k)
for k in seen: print(k)
print('--- per-layer l3 ---')
for tag,layer,d,t in recs[:400]:
    if layer in (2,3,4) and tag in ('attn','x-add','q-proj','k-proj','v-proj','gdn-in','mix'):
        print(tag,layer,d,t)
