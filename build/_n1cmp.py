import io, struct, sys

def load(f):
    d = io.open(f, 'rb').read()
    recs = []; o = 0
    while o < len(d):
        h = struct.unpack('<18i', d[o:o+72]); o += 72
        name = bytes(bytearray(v & 0xFF for v in h[:15])).split(b'\x00')[0].decode('utf-8', 'replace')
        dim, layer, t = h[15], h[16], h[17]
        n = dim * t
        recs.append((name, layer, dim, t, d[o:o+n*2])); o += n*2
    return recs

for tag in ['n1', 'n2']:
    A = load('build/%s_a.bin' % tag); B = load('build/%s_b.bin' % tag)
    print('===', tag, 'recs', len(A), len(B))
    nd = 0
    for i, (ra, rb) in enumerate(zip(A, B)):
        if ra[:4] != rb[:4] or ra[4] != rb[4]:
            nd += 1
            if nd <= 6:
                print('  DIFF rec', i, ra[0], 'layer', ra[1], 'd', ra[2], 't', ra[3])
    print('  diffrecs', nd)
    for tg in [tag]:
        ia = [l for l in io.open('build/_%s_a.txt' % tg, encoding='utf-8', errors='replace').read().splitlines() if 'IDS' in l]
        ib = [l for l in io.open('build/_%s_b.txt' % tg, encoding='utf-8', errors='replace').read().splitlines() if 'IDS' in l]
        print('  IDS A', ia[:1], 'B', ib[:1])
