import struct
def records(path):
    d = open(path,'rb').read(); off=0; out=[]
    while off+72 <= len(d):
        hdr=d[off:off+72]; tag=hdr[:15].split(b'\x00')[0].decode('ascii','replace')
        dd,layer,t = struct.unpack('<iii', hdr[60:72]); nb=dd*t*2
        body=d[off+72:off+72+nb]
        if len(body)!=nb: break
        out.append((tag,layer,t,dd,body)); off+=72+nb
    return out
a=records('build/dt_a.bin'); b=records('build/dt_b.bin')
ra,rb = a[20],b[20]
d,t = ra[3],ra[2]
print('rec20 tag',ra[0],'d',d,'t',t)
n=d*t
rows = n//d
per_token={}
per_head={}
for j in range(n):
    if ra[4][2*j:2*j+2]==rb[4][2*j:2*j+2]: continue
    row=j//d; dim=j%d
    head=row//3; tok=row%3
    per_token[tok]=per_token.get(tok,0)+1
    per_head[head]=per_head.get(head,0)+1
print('diff by token (of %d per token):'%(rows//3* d), per_token)
print('diff by head:', {k:per_head[k] for k in sorted(per_head)})
# also dim distribution
dims=[j%d for j in range(n) if ra[4][2*j:2*j+2]!=rb[4][2*j:2*j+2]]
print('dims covered: min',min(dims),'max',max(dims),'count',len(dims))
# compare magnitude of diffs
def bf(x,i):
    bits=x[2*i]|(x[2*i+1]<<8); return struct.unpack('<f', struct.pack('<I', bits<<16))[0]
import statistics
A=[bf(ra[4],j) for j in range(n)]; B=[bf(rb[4],j) for j in range(n)]
da=[(A[j],B[j]) for j in range(n) if ra[4][2*j:2*j+2]!=rb[4][2*j:2*j+2]]
print('A mean abs %.6g  B mean abs %.6g' % (sum(abs(x) for x in A)/n, sum(abs(x) for x in B)/n))
print('max |diff| %.6g' % max(abs(x-y) for x,y in da))
print('rel examples:', [(round(x,6), round(y,6)) for x,y in da[:5]])
