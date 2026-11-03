# 裁决：artifact 的 gdn/value、gdn/z 行序是 tiled（GGUF 原生）还是 grouped（untile 后）
# 官方 iamwavecut gguf_blocks.py: value=untiled_rows(2*2048), z=untiled_rows(0)
#   untiled_rows(base)[r] = base + perm[gh]*128 + lane, perm[h]=(h%3)*16+h//3
# 用昨天通过验证的 scan_all_bindings 解析（GGUF_DATA=10994848, Q2B={23:136,29:56}）
import struct, json
ART = r'E:\ninfer-models\qwen3_8_27b_gsq_iq3s.ninfer'
GGUF = r'S:\NLP自然语言\Qwen3.8-27B-GSQ-RCO-IQ3_S.gguf'
ART_HDR = 249856
GGUF_DATA = 10994848
GDN_KEY_DIM, GDN_VALUE_DIM, GDN_HEAD_DIM = 2048, 6144, 128
GDN_VALUE_HEADS, GDN_KEY_HEADS = 48, 16
BLOCK = {'gguf_iq4_xs': 136, 'gguf_iq2_xs': 74, 'gguf_iq2_xxs': 66, 'gguf_iq2_s': 82,
         'gguf_iq3_s': 110, 'gguf_iq4_nl': 144, 'gguf_q4_k': 144, 'gguf_q8_0': 34,
         'gguf_iq1_s': 50, 'gguf_iq1_m': 56, 'gguf_iq3_xxs': 98, 'gguf_q2_k': 84}
Q2B = {10: 84, 11: 110, 12: 144, 13: 176, 14: 210, 16: 66, 17: 74, 18: 98,
       19: 50, 20: 144, 21: 110, 22: 82, 23: 136, 29: 56}

# GGUF parse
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
for _ in range(n_kv):
    read_str(g); t = struct.unpack('<I', g.read(4))[0]; read_val(g, t)
gg = {}
for _ in range(n_t):
    name = read_str(g); nd = struct.unpack('<I', g.read(4))[0]
    dims = struct.unpack('<'+'Q'*nd, g.read(8*nd)); qtype = struct.unpack('<I', g.read(4))[0]; off = struct.unpack('<Q', g.read(8))[0]
    gg[name] = (dims, qtype, off)
gguf_by_name = {n: (d, q, GGUF_DATA + off) for n, (d, q, off) in gg.items()}

# artifact parse
a = open(ART, 'rb'); hd = a.read(32); jb = struct.unpack('<Q', hd[8:16])[0]; a.seek(32)
hdr = json.loads(a.read(jb))
objs = {o['id']: o for o in hdr['objects']}
binds = hdr['bindings']

P = np_perm = [(h % 3) * 16 + h // 3 for h in range(48)]

def get_obj(v):
    if 'parts' in v:
        p = v['parts'][0]; return objs[p['object']], p['range'][0], p['range'][1], 'PARTS'
    return objs[v['object']], 0, 0, 'DIRECT'

def art_rows(name):
    v = binds[name]
    o, r0, r1, bt = get_obj(v)
    fmt = o.get('format'); shape = o['shape']
    ncols = shape[1]
    if bt == 'PARTS':
        start_row = r0 // ncols; nrows = (r1 - r0) // ncols
    else:
        start_row = 0; nrows = shape[0]
    return o, start_row, nrows, fmt

def gguf_row(gname, row, ncols, qt):
    dims, qtype, soff = gguf_by_name[gname]
    rb = (ncols // 256) * Q2B[qt]
    g.seek(soff + row * rb)
    return g.read(rb)

def compare_field(layer, field):
    name = f'text/layers/{layer}/gdn/{field}'
    if name not in binds: return None
    o, start_row, nrows, fmt = art_rows(name)
    if fmt not in BLOCK: return None
    qt = next((q for q, b in Q2B.items() if b == BLOCK[fmt] and q in (23, 29, 20, 21, 22, 16, 15, 18, 3, 11)), None)
    if qt is None:
        # fall back to the GGUF source's own qtype
        return None
    ncols = o['shape'][1]
    rb = (ncols // 256) * BLOCK[fmt]
    gsrc, gbase = {'query': ('attn_qkv.weight', 0),
                   'key': ('attn_qkv.weight', GDN_KEY_DIM),
                   'value': ('attn_qkv.weight', 2 * GDN_KEY_DIM),
                   'z': ('attn_gate.weight', 0)}[field]
    gsrc = f'blk.{layer}.{gsrc}'
    if gsrc not in gguf_by_name: return None
    sdims, sqt, soff = gguf_by_name[gsrc]
    gcols = sdims[0]; greb = (gcols // 256) * Q2B.get(sqt, 0)
    if greb != rb:
        return ('ROWBYTES', rb, greb, sqt, nrows, 0, 0)
    seq_ok = unt_ok = 0
    for r in range(nrows):
        a.seek(ART_HDR + o['offset'] + (start_row + r) * rb)
        A = a.read(rb)
        gh, lane = r // GDN_HEAD_DIM, r % GDN_HEAD_DIM
        unt_row = gbase + P[gh] * GDN_HEAD_DIM + lane
        if A == gguf_row(gsrc, gbase + r, gcols, sqt): seq_ok += 1
        if A == gguf_row(gsrc, unt_row, gcols, sqt): unt_ok += 1
    return (fmt, nrows, seq_ok, unt_ok)

for layer in (0, 1, 2, 4, 9, 13, 60):
    print(f'--- layer {layer} ---')
    for field in ('query', 'key', 'value', 'z'):
        res = compare_field(layer, field)
        if res is None:
            print(f'  {field:6s}: n/a'); continue
        if res[0] == 'ROWBYTES':
            print(f'  {field:6s}: ROWBYTES art={res[1]} gguf={res[2]} qtype={res[3]}'); continue
        fmt, nrows, seq_ok, unt_ok = res
        verdict = 'UNTILED(grouped)' if unt_ok > seq_ok else ('SEQUENTIAL(tiled)' if seq_ok > unt_ok else 'tie/zero')
        print(f'  {field:6s} {fmt:12s} seq={seq_ok}/{nrows} unt={unt_ok}/{nrows} -> {verdict}')
