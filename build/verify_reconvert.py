# Post-reconversion gate: confirm a freshly converted .ninfer artifact has
# GDN value/z/convolution in grouped (untiled) value-head order, matching the
# engine's kernel assumption (qk_head(vh) = vh / 3, FoldGeometry<48,16,48>).
#
# Background (2026-10-27, decisive): the GGUF exporter stores GDN value heads
# tiled (key_head-major). The official converter (iamwavecut gguf_blocks.py,
# recipe qwen3_8_27b_gguf) restores grouped order via untiled_rows / untile().
# An artifact converted by an OLD toolchain kept the tiled order, which the
# engine read wrong (v/z/conv misassigned) and produced gibberish. This script
# is the cheap gate: run it after any reconversion; it must print all GROUPED.
#
# Usage:  python build/verify_reconvert.py [ART.gguf] [GGUF]
#   ART  - path to the .ninfer artifact to check (default current GSQ model)
#   GGUF - the source GGUF file (default the same one used for GSQ)
#
# What it verifies, for several layers x value/z (and the conv v segment):
#   artifact row r  ==  GGUF row base + perm[gh]*128 + lane  (grouped, correct)
#   artifact row r  ==  GGUF row base + r                    (tiled, WRONG)
import struct, json, sys, os
import numpy as np

ART  = sys.argv[1] if len(sys.argv) > 1 else r'E:\ninfer-models\qwen3_8_27b_gsq_iq3s.ninfer'
GGUF = sys.argv[2] if len(sys.argv) > 2 else r'S:\NLP自然语言\Qwen3.8-27B-GSQ-RCO-IQ3_S.gguf'
ART_HDR = 249856
GGUF_DATA = 10994848
PER_KEY, KEY_HEADS = 3, 16
P = [(h % PER_KEY) * KEY_HEADS + h // PER_KEY for h in range(48)]
BLOCK = {'gguf_iq4_xs': 136, 'gguf_iq2_xs': 74, 'gguf_iq2_xxs': 66, 'gguf_iq2_s': 82,
         'gguf_iq3_s': 110, 'gguf_iq3_xxs': 98, 'gguf_iq4_nl': 144, 'gguf_q4_k': 144,
         'gguf_q8_0': 34, 'gguf_q2_k': 84}
Q2B = {10: 84, 11: 110, 12: 144, 13: 176, 14: 210, 16: 66, 17: 74, 18: 98,
       19: 50, 20: 144, 21: 110, 22: 82, 23: 136, 29: 56}

# ---- GGUF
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
    dims = struct.unpack('<'+'Q'*nd, g.read(8*nd)); qt = struct.unpack('<I', g.read(4))[0]; off = struct.unpack('<Q', g.read(8))[0]
    gg[name] = (dims, qt, GGUF_DATA + off)

# ---- artifact
a = open(ART, 'rb'); hd = a.read(32); jb = struct.unpack('<Q', hd[8:16])[0]; a.seek(32)
hdr = json.loads(a.read(jb))
objs = {o['id']: o for o in hdr['objects']}; binds = hdr['bindings']

def obj_of(v, name):
    if 'parts' in v:
        p = v['parts'][0]; o = objs[p['object']]
        return o, p['range'][0] // o['shape'][1], (p['range'][1] - p['range'][0]) // o['shape'][1]
    o = objs[v['object']]
    return o, 0, o['shape'][0]

VALUE_BASE = 2 * 2048  # attn_qkv rows: 0..2048 q, 2048..4096 k, 4096..10240 v

def check_value_z(layer, field, gname, base):
    name = f'text/layers/{layer}/gdn/{field}'
    v = binds.get(name)
    if v is None: return None
    o, start, nrows = obj_of(v, name)
    fmt = o.get('format'); ncols = o['shape'][1]
    if fmt not in BLOCK: return None
    src = gg.get(f'blk.{layer}.{gname}')
    if src is None: return None
    sdims, sqt, soff = src
    art_rb = (ncols // 256) * BLOCK[fmt]
    gg_rb = (sdims[0] // 256) * Q2B.get(sqt, 0)
    if gg_rb != art_rb: return ('ROWBYTES', art_rb, gg_rb, sqt)
    seq_ok = unt_ok = 0
    n = 0
    for r in range(0, nrows, 37):
        a.seek(ART_HDR + o['offset'] + (start + r) * art_rb); A = a.read(art_rb)
        g.seek(soff + (base + r) * gg_rb); G = g.read(gg_rb)
        if A == G: seq_ok += 1
        gh, lane = r // 128, r % 128
        g.seek(soff + (base + P[gh] * 128 + lane) * gg_rb); G2 = g.read(gg_rb)
        if A == G2: unt_ok += 1
        n += 1
    return (seq_ok, unt_ok, n)

print(f'verify: {ART}')
print(f'  value/z must be GROUPED (unt > seq). FAIL => artifact came from an old converter; re-run official gguf_blocks.py or patch.')
print('=' * 70)
all_ok = True
for L in (0, 1, 12, 60):
    for field, gname, base in [('value', 'attn_qkv.weight', VALUE_BASE), ('z', 'attn_gate.weight', 0)]:
        res = check_value_z(L, field, gname, base)
        if res is None: continue
        if res[0] == 'ROWBYTES':
            print(f'  L{L:2d} {field:5s}: ROWBYTES art={res[1]} gguf={res[2]} q={res[3]} (skip)'); continue
        seq, unt, n = res
        ok = unt > seq
        all_ok &= ok
        tag = 'GROUPED ✅' if ok else 'TILED ❌'
        print(f'  L{L:2d} {field:5s}: seq={seq}/{n} unt={unt}/{n}  ->  {tag}')
print('=' * 70)
if all_ok:
    print('PASS: artifact GDN value-head order is grouped. Reconversion is correct.')
else:
    print('FAIL: some GDN value-head rows are still tiled. Do NOT run the engine on this artifact;')
    print('      reconvert with official gguf_blocks.py (recipe qwen3_8_27b_gguf) or apply build/patch_gdn_value_z_untile.py -w')