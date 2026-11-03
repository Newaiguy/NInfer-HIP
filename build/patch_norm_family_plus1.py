# Patch ALL RMSNorm-family weights in the artifact that were stored as (GGUF - 1.0):
#   input_norm (64), post_attention_norm (64), final_norm (1)
# (attention q/k norm were patched separately; ssm_norm is already correct.)
# Safety: each segment is only written when bf16(bytes + 1.0) == GGUF f32->bf16 exactly.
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
    return (f32.view('<u4') >> np.uint32(16)).astype(np.uint16).tobytes()

# build target list
targets = []
# 64 input_norm
for L in range(64):
    targets.append((f'text/layers/{L}/input_norm', f'blk.{L}.attn_norm.weight'))
# 64 post_attention_norm
for L in range(64):
    targets.append((f'text/layers/{L}/post_attention_norm', f'blk.{L}.post_attention_norm.weight'))
# final_norm
targets.append(('text/final_norm', 'output_norm.weight'))

resolved = []
for bindname, gname in targets:
    v = binds.get(bindname)
    if v is None:
        print(f'skip {bindname}: no binding'); continue
    if 'parts' in v:
        print(f'WARN {bindname}: parts binding, skip'); continue
    o = objs[v['object']]
    n = o.get('shape', [0])[0]
    if o.get('format') != 'bf16':
        print(f'skip {bindname}: fmt={o.get("format")}'); continue
    src = gguf_by_name.get(gname)
    if src is None:
        print(f'skip {bindname}: no gguf {gname}'); continue
    sdims, sqtype, soff = src
    if sqtype != 0:
        print(f'skip {bindname}: gguf qtype {sqtype}'); continue
    resolved.append((bindname, ART_HDR + o['offset'], n, soff))
print(f'{len(resolved)} norm segments to check/patch')

with open(ART, 'r+b') as f:
    mm = mmap.mmap(f.fileno(), 0)
    written = 0; skipped = 0
    for bindname, seg_base, n, soff in resolved:
        raw = bytes(mm[seg_base:seg_base + n*2])
        new = bf16_bytes_add1(raw)
        g.seek(soff); gb = g.read(n*4)
        gbf16 = (np.frombuffer(gb, dtype='<f4').view('<u4') >> np.uint32(16)).astype(np.uint16).tobytes()
        if new != gbf16:
            # not a (GGUF-1.0) segment -> leave untouched
            skipped += 1
            continue
        before = hashlib.md5(raw).hexdigest()[:12]
        mm[seg_base:seg_base + n*2] = new
        written += 1
    mm.flush()
    mm.close()
print(f'NORM PATCH: written={written} skipped(already-correct)={skipped}')