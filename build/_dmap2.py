import struct
def bf16(b): return struct.unpack('<f', b'\x00\x00'+b)[0]
def recs(p):
    d=open(p,'rb').read(); out=[]; i=0
    while i+72<=len(d):
        h=struct.unpack('<18i', d[i:i+72])
        tag=struct.pack('<15i',*h[:15]).split(b'\x00')[0].decode('latin1')
        dsz,layer,t=h[15],h[16],h[17]; n=dsz*t
        out.append((tag,dsz,layer,t,d[i+72:i+72+n*2])); i+=72+n*2
    return out
a=recs(r'D:/ninfer-hip-migrate/build/dq_a.bin'); b=recs(r'D:/ninfer-hip-migrate/build/dq_b.bin')
for idx,(ra,rb) in enumerate(zip(a,b)):
    if idx>40: break
    same = ra[4]==rb[4]
    print(f'{idx:3d} {ra[0]:10s} L{ra[2]:3d} d={ra[1]:5d} t={ra[3]:3d} {"SAME" if same else "DIFF"}')
