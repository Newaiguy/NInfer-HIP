import struct
def bf16(b):
    return struct.unpack('<f', b'\x00\x00'+b)[0]
def recs(p):
    d=open(p,'rb').read(); out=[]; i=0
    while i+72<=len(d):
        h=struct.unpack('<18i', d[i:i+72])
        tag=struct.pack('<15i',*h[:15]).split(b'\x00')[0].decode('latin1')
        dsz,layer,t=h[15],h[16],h[17]
        n=dsz*t
        body=d[i+72:i+72+n*2]
        out.append((tag,dsz,layer,t,body))
        i+=72+n*2
    return out
a=recs(r'D:/ninfer-hip-migrate/build/dq_a.bin'); b=recs(r'D:/ninfer-hip-migrate/build/dq_b.bin')
print('records',len(a),len(b))
seen={}
for idx,(ra,rb) in enumerate(zip(a,b)):
    if ra[0]!=rb[0] or ra[3]!=rb[3]:
        print('MISMATCH', idx, ra[0],rb[0], ra[3],rb[3]); break
    if ra[4]==rb[4]: continue
    key=ra[0]
    if key in seen: continue
    seen[key]=1
    na=len(ra[4])//2
    diffs=[]
    mx=0.0
    for i in range(na):
        xa=bf16(ra[4][2*i:2*i+2]); xb=bf16(rb[4][2*i:2*i+2])
        if xa!=xb:
            diffs.append((i,xa,xb))
            den=max(abs(xa),abs(xb),1e-9)
            mx=max(mx,abs(xa-xb)/den)
    print(f'TAG {ra[0]} rec#{idx} d={ra[1]} layer={ra[2]} t={ra[3]} diff={len(diffs)}/{na} maxrel={mx:.3e}')
    for i,xa,xb in diffs[:4]:
        print(f'   [{i}] A={xa:.6g} B={xb:.6g}')
print('tags overview:', sorted(seen.keys()))
