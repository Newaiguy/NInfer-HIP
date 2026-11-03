import struct, sys

def records(path):
    d = open(path,'rb').read()
    off = 0
    out = []
    n = len(d)
    while off + 72 <= n:
        hdr = d[off:off+72]
        tag = hdr[:15].split(b'\x00')[0].decode('ascii','replace')
        dd, layer, t = struct.unpack('<iii', hdr[60:72])
        nb = dd*t*2
        body = d[off+72:off+72+nb]
        if len(body) != nb:
            out.append((tag, layer, t, dd, None)); break
        out.append((tag, layer, t, dd, body))
        off += 72 + nb
    return out

a = records('build/dt_a.bin')
b = records('build/dt_b.bin')
print('records', len(a), len(b))
bufs = [b'%04x' % struct.unpack('<H', bytes([0,0]))[0]]  # noop
def bf(x, i):
    bits = x[2*i] | (x[2*i+1]<<8)
    return struct.unpack('<f', struct.pack('<I', bits<<16))[0]
first = None
for i,(ra, rb) in enumerate(zip(a,b)):
    ta, la, tta, da, ba = ra
    tb, lb, ttb, db, bb = rb
    if (ta,la,tta,da) != (tb,lb,ttb,db):
        print('SHAPE MISMATCH at', i, ra[:4], rb[:4]); break
    if ba is None or bb is None:
        print('TRUNC at', i); break
    if ba == bb:
        continue
    n = da*tta
    diffs = [j for j in range(n) if ba[2*j:2*j+2] != bb[2*j:2*j+2]]
    if first is None:
        first = i
        print('FIRST DIFF rec=%d tag=%s layer=%d t=%d d=%d ndiff=%d' % (i, ta, la, tta, da, len(diffs)))
        for j in diffs[:5]:
            print('   elem %d: A=%r(%d bits bf=%.6g) B=%r(bf=%.6g)' % (j, bf(ba,j), ba[2*j]|(ba[2*j+1]<<8), bf(ba,j), bf(bb,j), ))
    # summary per tag
print('first diff rec index', first)
# per-tag first diff index
seen = {}
for i,(ra, rb) in enumerate(zip(a,b)):
    tag = ra[0]
    if tag in seen: continue
    if ra[4] != rb[4]:
        seen[tag] = i
print('first-diff index per tag:', seen)
