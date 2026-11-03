# Post-patch verification: value/z/conv should now be UNTILED (grouped), i.e.
# artifact row h == GGUF row base + P[h//128]*128 + h%128
import struct, json, numpy as np
ART = r'E:\ninfer-models\qwen3_8_27b_gsq_iq3s.ninfer'
GGUF = r'S:\NLP自然语言\Qwen3.8-27B-GSQ-RCO-IQ3_S.gguf'
ART_HDR = 249856; GGUF_DATA = 10994848
BLOCK = {'gguf_iq4_xs': 136, 'gguf_iq2_xs': 74, 'gguf_iq2_xxs': 66, 'gguf_iq2_s': 82,
         'gguf_iq3_s': 110, 'gguf_iq3_xxs': 98, 'gguf_iq4_nl': 144, 'gguf_q4_k': 144,
         'gguf_q8_0': 34, 'gguf_q2_k': 84}
Q2B = {10: 84, 11: 110, 12: 144, 13: 176, 14: 210, 16: 66, 17: 74, 18: 98,
       19: 50, 20: 144, 21: 110, 22: 82, 23: 136, 29: 56}
P = [(h % 3) * 16 + h // 3 for h in range(48)]
g = open(GGUF, 'rb'); g.read(4); g.read(4)
n_t = struct.unpack('<Q', g.read(8))[0]; n_kv = struct.unpack('<Q', g.read(8))[0]
def read_str(fh):
    n = struct.unpack('<Q', fh.read(8))[0]; return fh.read(n).decode('utf-8', 'replace')
def read_val(fh, t):
    if t == 8:
        n = struct.unpack('<Q', fh.read(8))[0]; return fh.read(n)
    if t == 9:
        et = struct.unpack('<I', fh.read(4))[0]; n = struct.unpack('<Q', fh.read(8))[0]
        return [read_val(fh, et) for _ in range(n)]
    if t in (10, 11, 12): return fh.read(8)
    if t in (0, 1, 7): return fh.read(1)
    if t in (2, 3): return fh.read(2)
    return fh.read(4)
for _ in range(n_kv): read_str(g); t = struct.unpack('<I', g.read(4))[0]; read_val(g, t)
gg = {}
for _ in range(n_t):
    name = read_str(g); nd = struct.unpack('<I', g.read(4))[0]
    dims = struct.unpack('<'+'Q'*nd, g.read(8*nd)); qtype = struct.unpack('<I', g.read(4))[0]; off = struct.unpack('<Q', g.read(8))[0]
    gg[name] = (dims, qtype, GGUF_DATA + off)
gguf_by_name = {n: (d, q, o) for n, (d, q, o) in gg.items()}
a = open(ART, 'rb'); hd = a.read(32); jb = struct.unpack('<Q', hd[8:16])[0]; a.seek(32)
hdr = json.loads(a.read(jb))
objs = {o['id']: o for o in hdr['objects']}; binds = hdr['bindings']
def obj_of(v):
    if 'parts' in v:
        p = v['parts'][0]; o = objs[p['object']]
        return o, p['range'][0] // o['shape'][1], (p['range'][1] - p['range'][0]) // o['shape'][1]
    o = objs[v['object']]; return o, 0, o['shape'][0]
def check(layer, field, gname, base):
    name = f'text/layers/{layer}/gdn/{field}'
    v = binds[name]; o, start_row, nrows = obj_of(v)
    fmt = o['format']; ncols = o['shape'][1]
    if fmt not in BLOCK: return None
    sdims, sqt, soff = gguf_by_name[f'blk.{layer}.{gname}']
    ggcols = sdims[0]; gg_rb = (ggcols // 256) * Q2B.get(sqt, 0)
    art_rb = (ncols // 256) * BLOCK[fmt]
    if gg_rb != art_rb: return ('ROWBYTES', art_rb, gg_rb, sqt)
    seq_ok = unt_ok = 0
    for r in range(0, nrows, 37):
        a.seek(ART_HDR + o['offset'] + (start_row + r) * art_rb); A = a.read(art_rb)
        g.seek(soff + (base + r) * gg_rb); G = g.read(gg_rb)
        if A == G: seq_ok += 1
        gh, lane = r // 128, r % 128
        g.seek(soff + (base + P[gh]*128 + lane) * gg_rb); G2 = g.read(gg_rb)
        if A == G2: unt_ok += 1
    return (seq_ok, unt_ok, nrows // 37)
print('=== Post-patch (expect UNTILE match) ===')
for L in (0, 1, 12, 60):
    for field, gname, base in [('value', 'attn_qkv.weight', 4096), ('z', 'attn_gate.weight', 0)]:
        res = check(L, field, gname, base)
        if res is None: print(f'  L{L} {field}: n/a'); continue
        if res[0] == 'ROWBYTES': print(f'  L{L} {field}: ROWBYTES art={res[1]} gguf={res[2]} q={res[3]}'); continue
        seq, unt, n = res
        verdict = 'GROUPED(untile)' if unt > seq else ('TILED(seq)' if seq > unt else 'tie')
        print(f'  L{L} {field:5s}: seq={seq}/{n} unt={unt}/{n} -> {verdict}')
