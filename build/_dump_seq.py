
import struct, sys
def load(path):
    recs=[]
    with open(path,'rb') as f: data=f.read()
    off=0
    while off+72<=len(data):
        hdr=data[off:off+72]
        tag=hdr[0:15].split(b'\x00')[0].decode('latin1')
        d,layer,t=struct.unpack('<iii',hdr[60:72])
        off+=72
        n=d*t*2
        if off+n>len(data): break
        recs.append((tag,layer,d,t))
        off+=n
    return recs
for p in sys.argv[1:]:
    r=load(p)
    print("=== "+p+" recs="+str(len(r)))
    for i,(tag,layer,d,t) in enumerate(r):
        if i<8 or tag in ('embed','embed-d','final-dec','final-pre'):
            print(" %3d %-10s L%-3d d=%d t=%d"%(i,tag,layer,d,t))
