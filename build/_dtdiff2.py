import struct

def records(path):
    d = open(path,'rb').read()
    off = 0; out = []
    n = len(d)
    while off + 72 <= n:
        hdr = d[off:off+72]
        tag = hdr[:15].split(b'\x00')[0].decode('ascii','replace')
        dd, layer, t = struct.unpack('<iii', hdr[60:72])
        nb = dd*t*2
        body = d[off+72:off+72+nb]
        if len(body) != nb: break
        out.append((tag, layer, t, dd, body)); off += 72+nb
    return out

a = records('build/dt_a.bin'); b = records('build/dt_b.bin')
print('records', len(a))
def bits(x,i): return x[2*i] | (x[2*i+1]<<8)
def bf(x,i): return struct.unpack('<f', struct.pack('<I', bits(x,i)<<16))[0]
for i,(ra,rb) in enumerate(zip(a,b)):
    eq = 'SAME' if ra[4]==rb[4] else 'DIFF'
    if i<26 or ra[4]!=rb[4]:
        print(i, ra[0], 'layer=%d'%ra[1], 'd=%d t=%d'%(ra[3],ra[2]), eq)
    if i>30 and ra[4]!=rb[4] and i>40: break
print()
nd = [i for i,(ra,rb) in enumerate(zip(a,b)) if ra[4]!=rb[4]]
print('total differing records:', len(nd), 'of', len(a))
print('differing tags set:', sorted({a[i][0] for i in nd}))
print('same tags:', sorted({a[i][0] for i in range(len(a)) if a[i][4]==b[i][4]}))
# for the first diff, show value spread
ra, rb = a[20], b[20]
n = ra[3]*ra[2]
diffs = [j for j in range(n) if ra[4][2*j:2*j+2] != rb[4][2*j:2*j+2]]
print('first diff rec20 ndiff=%d/%d' % (len(diffs), n))
for j in diffs[:6]:
    print('  elem', j, 'A bits=%04x %.6g' % (bits(ra[4],j), bf(ra[4],j)), 'B bits=%04x %.6g' % (bits(rb[4],j), bf(rb[4],j)))
