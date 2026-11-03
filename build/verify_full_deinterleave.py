# Full verification: for EVERY gdn layer, artifact value/z segment de-interleaved
# must equal GGUF attn_qkv value rows / attn_gate rows byte-for-byte.
import struct, json, re

ART = r'E:\ninfer-models\qwen3_8_27b_gsq_iq3s.ninfer'
GGUF = r'S:\NLP自然语言\Qwen3.8-27B-GSQ-RCO-IQ3_S.gguf'
ART_HDR = 249856

with open(ART, 'rb') as f:
    hd = f.read(32); jb = struct.unpack('<Q', hd[8:16])[0]; f.seek(32)
    hdr = json.loads(f.read(jb))
objs = {o['id']: o for o in hdr['objects']}
binds = hdr['bindings']

# GGUF tensor table
f = open(GGUF, 'rb')
f.read(4); f.read(4); n_tensors = struct.unpack('<Q', f.read(8))[0]; n_kv = struct.unpack('<Q', f.read(8))[0]
def read_str(f):
    n = struct.unpack('<Q', f.read(8))[0]; return f.read(n).decode('utf-8', 'replace')
def read_val(f, t):
    if t == 0: return f.read(1)
    if t == 1: return f.read(1)
    if t == 2: return f.read(2)
    if t == 3: return f.read(2)
    if t == 4: return f.read(4)
    if t == 5: return f.read(4)
    if t == 6: return f.read(4)
    if t == 7: return f.read(1)
    if t == 8:
        n = struct.unpack('<Q', f.read(8))[0]; return f.read(n)
    if t == 9:
        et = struct.unpack('<I', f.read(4))[0]; n = struct.unpack('<Q', f.read(8))[0]
        return [read_val(f, et) for _ in range(n)]
    if t == 10: return f.read(8)
    if t == 11: return f.read(8)
    if t == 12: return f.read(8)
for _ in range(n_kv):
    read_str(f); t = struct.unpack('<I', f.read(4))[0]; read_val(f, t)
gguf_off = {}
for _ in range(n_tensors):
    name = read_str(f)
    nd = struct.unpack('<I', f.read(4))[0]
    dims = struct.unpack('<'+'Q'*nd, f.read(8*nd))
    qtype = struct.unpack('<I', f.read(4))[0]
    off = struct.unpack('<Q', f.read(8))[0]
    gguf_off[name] = (dims, qtype, 10994848 + off)
f.close()

BLOCK = {'gguf_iq4_xs': 136, 'gguf_iq2_xs': 74, 'gguf_iq2_xxs': 66, 'gguf_iq2_s': 82,
         'gguf_iq3_s': 110, 'gguf_iq3_xxs': 98, 'gguf_iq4_nl': 144, 'gguf_q4_k': 144,
         'gguf_q8_0': 34, 'gguf_q2_k': 34}

a = open(ART, 'rb')

def segment(name):
    """Return (file_offset_of_row0, nrows, ncols, blockbytes) for the gdn field binding."""
    v = binds[name]
    if 'parts' in v:
        p = v['parts'][0]; o = objs[p['object']]
        fmt = o.get('format')
        if fmt not in BLOCK: return None
        ncols = o.get('shape', [0, 0])[1]
        start_row = p['range'][0] // ncols
        nrows = (p['range'][1] - p['range'][0]) // ncols
        base = ART_HDR + o['offset'] + start_row * (ncols // 256) * BLOCK[fmt]
        return base, nrows, ncols, BLOCK[fmt]
    return None

def gguf_rows(name):
    dims, qtype, off = gguf_off[name]
    ncols = dims[0]   # GGUF ne[0] = columns (hidden)
    nrows = dims[1]
    return off, nrows, ncols

ok_all = True
for layer in range(64):
    bn = f'text/layers/{layer}/gdn/'
    # value: artifact rows = GGUF attn_qkv rows [4096, 10240) but stride-3 interleaved
    seg = segment(bn + 'value')
    if seg is None: continue
    base, nrows, ncols, bb = seg
    off, gr, gc = gguf_rows(f'blk.{layer}.attn_qkv.weight')
    gv_start = 4096  # value rows begin
    # artifact row r (0..nrows) contains GGUF row gv_start + perm(r)
    # perm: block i -> GGUF block 16*(i%3)+i//3, i = r//128
    allok = True
    for r in range(0, nrows, 128):
        i = r // 128
        gr_art = gv_start + 128 * (16 * (i % 3) + i // 3)
        a.seek(base + r * (ncols // 256) * bb)
        f.seek(off + gr_art * (gc // 256) * bb)
        if a.read(128 * (ncols // 256) * bb) != f.read(128 * (ncols // 256) * bb):
            print(f'layer {layer} value MISMATCH at art row {r} (gguf row {gr_art})')
            allok = False
            ok_all = False
            break
    # z: artifact rows = GGUF attn_gate rows [0, 6144) interleaved
    segz = segment(bn + 'z')
    if segz is None: continue
    basez, nrz, ncz, bbz = segz
    offz, grz, gcz = gguf_rows(f'blk.{layer}.attn_gate.weight')
    allz = True
    for r in range(0, nrz, 128):
        i = r // 128
        gr_art = 128 * (16 * (i % 3) + i // 3)
        a.seek(basez + r * (ncz // 256) * bbz)
        f.seek(offz + gr_art * (gcz // 256) * bbz)
        if a.read(128 * (ncz // 256) * bbz) != f.read(128 * (ncz // 256) * bbz):
            print(f'layer {layer} z MISMATCH at art row {r} (gguf row {gr_art})')
            allz = False
            ok_all = False
            break
    if allok and allz:
        print(f'layer {layer}: value+z de-interleave == GGUF 100%')
print('ALL OK:', ok_all)
a.close()