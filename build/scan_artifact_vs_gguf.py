# Systematic scan: every artifact tensor binding vs its GGUF source.
# Verify GGUF source identity & layout. Reports only bindings that differ
# from a plain sequential copy of the GGUF rows they claim.
import struct, json, hashlib, os

ART = r'E:\ninfer-models\qwen3_8_27b_gsq_iq3s.ninfer'
GGUF = r'S:\NLP自然语言\Qwen3.8-27B-GSQ-RCO-IQ3_S.gguf'
ART_HDR = 249856

# ---- parse artifact header
with open(ART, 'rb') as f:
    hd = f.read(32); jb = struct.unpack('<Q', hd[8:16])[0]; f.seek(32)
    hdr = json.loads(f.read(jb))
objs = {o['id']: o for o in hdr['objects']}
binds = hdr['bindings']

# ---- parse GGUF tensor table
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
gguf_tensors = []
for _ in range(n_tensors):
    name = read_str(f)
    nd = struct.unpack('<I', f.read(4))[0]
    dims = struct.unpack('<'+'Q'*nd, f.read(8*nd))
    qtype = struct.unpack('<I', f.read(4))[0]
    off = struct.unpack('<Q', f.read(8))[0]
    gguf_tensors.append((name, dims, qtype, off))
GGUF_DATA = f.tell()
f.seek(GGUF_DATA)  # keep f open for row compares
GGUF_DATA = 10994848
gguf_by_name = {n: (dims, qtype, GGUF_DATA + off) for n, dims, qtype, off in gguf_tensors}

# format -> block bytes per 256 elems
BLOCK = {'gguf_iq4_xs': 136, 'gguf_iq2_xs': 74, 'gguf_iq2_xxs': 66, 'gguf_iq2_s': 82,
         'gguf_iq3_s': 110, 'gguf_iq4_nl': 144, 'gguf_q4_k': 144, 'gguf_q8_0': 34,
         'gguf_iq1_s': 50, 'gguf_iq1_m': 56, 'gguf_iq3_xxs': 98}
a = open(ART, 'rb')

def read_art(off, n):
    a.seek(ART_HDR + off); return a.read(n)

def obj_bytes(o, rows, rowbytes):
    return read_art(o['offset'] + 0, rows*rowbytes) if rows*rowbytes <= o.get('bytes', 0) else None

# scan text/layers bindings
from collections import defaultdict
diffs = []
for name, v in binds.items():
    if not name.startswith('text/layers/') or 'gdn/' not in name:
        continue
    if 'parts' in v:
        # part of a packed object; determine source rows
        p = v['parts'][0]
        o = objs[p['object']]
        fmt = o.get('format')
        if fmt not in BLOCK: continue
        row_elems = o.get('shape', [0, 0])[1]
        start_row = p['range'][0] // row_elems
        nrows = (p['range'][1] - p['range'][0]) // row_elems
        ncols = row_elems
    else:
        o = objs[v['object']]
        fmt = o.get('format')
        if fmt not in BLOCK: continue
        shape = o.get('shape', [0, 0])
        nrows, ncols = shape[0], shape[1]
        start_row = 0
    # GGUF source guess: blk.L.<field>.weight
    import re
    m = re.match(r'text/layers/(\d+)/gdn/(\w+)', name)
    if not m: continue
    layer, field = int(m.group(1)), m.group(2)
    gguf_field = {'query': 'attn_qkv.weight', 'key': 'attn_qkv.weight',
                  'value': 'attn_qkv.weight', 'z': 'attn_gate.weight',
                  'output': 'ssm_out.weight', 'convolution': 'ssm_conv1d.weight'}.get(field)
    if gguf_field is None: continue
    src = gguf_by_name.get(f'blk.{layer}.{gguf_field}')
    if src is None: continue
    sdims, sqtype, soff = src
    srows, scols = sdims[1], sdims[0]
    if scols != ncols: continue
    rowbytes = (ncols // 256) * BLOCK[fmt]
    # sequential compare for the claimed GGUF row window
    # query rows are gguf rows [0,2048), key [2048,4096), value [4096,10240)
    field_start = {'query': 0, 'key': 2048, 'value': 4096, 'z': 0}.get(field, 0)
    if field in ('query', 'key', 'value'):
        g_start = field_start
        same = True; first_mm = None
        for r in range(min(nrows, 256)):
            a.seek(ART_HDR + o['offset'] + (start_row + r) * rowbytes)
            f.seek(soff + (g_start + r) * rowbytes)
            if a.read(rowbytes) != f.read(rowbytes):
                same = False; first_mm = (start_row + r, g_start + r); break
        if not same:
            diffs.append((name, 'vs', gguf_field, 'first_mm', first_mm, 'nrows', nrows))
    elif field == 'z':
        same = True; first_mm = None
        for r in range(min(nrows, 256)):
            a.seek(ART_HDR + o['offset'] + (start_row + r) * rowbytes)
            f.seek(soff + r * rowbytes)
            if a.read(rowbytes) != f.read(rowbytes):
                same = False; first_mm = (start_row + r, r); break
        if not same:
            diffs.append((name, 'vs', gguf_field, 'first_mm', first_mm, 'nrows', nrows))
    else:
        pass

print('total binding diffs found:', len(diffs))
for d in diffs[:20]:
    print(d)
# summarize by field
from collections import Counter
c = Counter(d[2] for d in diffs)
print('by gguf source:', dict(c))
c2 = Counter(d[0].split('/')[3] for d in diffs)
print('by gdn field:', dict(c2))