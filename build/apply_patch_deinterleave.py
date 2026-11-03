# Correct de-interleave patch: each segment uses ITS OWN block_bytes.
import struct, json, mmap, os, sys

ART = sys.argv[1] if len(sys.argv) > 1 else r'E:\ninfer-models\qwen3_8_27b_gsq_iq3s.ninfer'
ART_HDR = 249856
BLOCK = {'gguf_iq4_xs': 136, 'gguf_iq2_xs': 74, 'gguf_iq2_xxs': 66, 'gguf_iq2_s': 82,
         'gguf_iq3_s': 110, 'gguf_iq3_xxs': 98, 'gguf_iq4_nl': 144, 'gguf_q4_k': 144,
         'gguf_q8_0': 34, 'gguf_q2_k': 84}

with open(ART, 'rb') as f:
    hd = f.read(32); jb = struct.unpack('<Q', hd[8:16])[0]; f.seek(32)
    hdr = json.loads(f.read(jb))
objs = {o['id']: o for o in hdr['objects']}
binds = hdr['bindings']

targets = []
for name, v in binds.items():
    if not name.startswith('text/layers/') or 'gdn/' not in name:
        continue
    field = name.split('/')[-1]
    if field not in ('value', 'z') or 'parts' not in v:
        continue
    p = v['parts'][0]
    o = objs[p['object']]
    fmt = o.get('format')
    if fmt not in BLOCK:
        continue
    ncols = o.get('shape', [0, 0])[1]
    nrows = (p['range'][1] - p['range'][0]) // ncols
    if ncols % 256 != 0 or nrows != 6144:
        continue
    bb = BLOCK[fmt]
    rowbytes = (ncols // 256) * bb
    start_row = p['range'][0] // ncols
    seg_base = ART_HDR + o['offset'] + start_row * rowbytes
    block_bytes = 128 * rowbytes
    targets.append((name, seg_base, bb, rowbytes, block_bytes))
    print(f'will patch {name}: base={seg_base} bb={bb} block_bytes={block_bytes}')

with open(ART, 'r+b') as f:
    mm = mmap.mmap(f.fileno(), 0)
    for idx, (name, seg_base, bb, rowbytes, block_bytes) in enumerate(targets):
        start = seg_base
        blocks = [bytes(mm[start + b*block_bytes : start + (b+1)*block_bytes]) for b in range(48)]
        for gb in range(48):
            b = 3 * (gb % 16) + (gb // 16)
            mm[start + gb*block_bytes : start + (gb+1)*block_bytes] = blocks[b]
        if idx % 5 == 0:
            print(f'patched {idx+1}/{len(targets)}')
    mm.flush()
    mm.close()
print(f'PATCHED {len(targets)} segments (correct per-segment block size).')
