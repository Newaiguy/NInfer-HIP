# Patch ALL attention query_norm / key_norm segments in the artifact:
# artifact stores (GGUF value - 1.0); add 1.0 back in bf16.
# Verified before writing: bf16(bytes + 1.0) == GGUF f32 -> bf16 for all 16 layers x 2.
import struct, json, mmap, hashlib, numpy as np

ART = r'E:\ninfer-models\qwen3_8_27b_gsq_iq3s.ninfer'
GGUF = r'S:\NLP自然语言\Qwen3.8-27B-GSQ-RCO-IQ3_S.gguf'
ART_HDR = 249856
GGUF_DATA = 10994848

with open(ART, 'rb') as f:
    hd = f.read(32); jb = struct.unpack('<Q', hd[8:16])[0]; f.seek(32)
    hdr = json.loads(f.read(jb))
objs = {o['id']: o for o in hdr['objects']}
binds = hdr['bindings']

g = open(GGUF, 'rb')
g.read(4); g.read(4); n_t = struct.unpack('<Q', g.read(8))[0]; n_kv = struct.unpack('<Q', g.read(8))[0]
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

def bf16_bytes_add1(raw):
    u = np.frombuffer(raw, dtype='<u2').astype(np.uint32)
    f32 = (u << np.uint32(16)).view('<f4').astype(np.float32) + np.float32(1.0)
    out = (f32.view('<u4') >> np.uint32(16)).astype(np.uint16).tobytes()
    return out

targets = []
for name, v in binds.items():
    if not (name.startswith('text/layers/') and '/attention/' in name and
            name.endswith(('query_norm', 'key_norm'))):
        continue
    m = name.split('/'); L = int(m[2]); fld = m[4]
    gn = 'attn_q_norm.weight' if fld == 'query_norm' else 'attn_k_norm.weight'
    src = gguf_by_name.get(f'blk.{L}.{gn}')
    if src is None:
        print(f'skip {name}: no gguf src'); continue
    sdims, sqtype, soff = src
    if sqtype != 0:
        print(f'skip {name}: gguf qtype {sqtype} not F32'); continue
    if 'parts' in v:
        print(f'WARN {name}: parts binding, skip'); continue
    o = objs[v['object']]
    n = o.get('shape', [0])[0]
    seg_base = ART_HDR + o['offset']
    targets.append((name, seg_base, n, soff))
    print(f'target {name}: base={seg_base} n={n} gguf_off={soff}')

print(f'{len(targets)} norm segments to patch')
if not targets:
    raise SystemExit('no targets')

with open(ART, 'r+b') as f:
    mm = mmap.mmap(f.fileno(), 0)
    for name, seg_base, n, soff in targets:
        raw = bytes(mm[seg_base:seg_base + n*2])
        new = bf16_bytes_add1(raw)
        # verify against GGUF (bf16 of gguf f32)
        g.seek(soff); gb = g.read(n*4)
        gbf16 = (np.frombuffer(gb, dtype='<f4').view('<u4') >> np.uint32(16)).astype(np.uint16).tobytes()
        if new != gbf16:
            print(f'  !! {name}: +1.0 != GGUF, SKIP'); continue
        before = hashlib.md5(raw).hexdigest()[:12]
        mm[seg_base:seg_base + n*2] = new
        print(f'  {name}: before={before} -> +1.0 written (== GGUF bf16)')
    mm.flush()
    mm.close()
print('NORM PATCH DONE')