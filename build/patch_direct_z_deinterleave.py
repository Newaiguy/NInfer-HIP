# Patch ALL DIRECT (non-parts) gdn/z segments in the artifact: de-interleave the
# 128-row blocks back to GGUF order.  Verified dry-run before writing:
#   new[gb*block:(gb+1)*block] = old[b*block:(b+1)*block], b = 3*(gb%16) + gb//16
# Operates in place via mmap; writes only the z byte ranges.  Prints before/after
# per-segment MD5 so a wrong run can be detected and reverted from the .bak copy.
import struct, json, mmap, hashlib, sys

ART = r'E:\ninfer-models\qwen3_8_27b_gsq_iq3s.ninfer'
GGUF = r'S:\NLP自然语言\Qwen3.8-27B-GSQ-RCO-IQ3_S.gguf'
ART_HDR = 249856
GGUF_DATA = 10994848
BLOCK = {'gguf_iq4_xs': 136, 'gguf_iq2_xs': 74, 'gguf_iq2_xxs': 66, 'gguf_iq2_s': 82,
         'gguf_iq3_s': 110, 'gguf_iq3_xxs': 98, 'gguf_iq4_nl': 144, 'gguf_q4_k': 144,
         'gguf_q8_0': 34, 'gguf_q2_k': 84}
Q2B = {10: 84, 11: 110, 12: 144, 13: 176, 14: 210, 16: 66, 17: 74, 18: 98,
       19: 50, 20: 144, 21: 110, 22: 82, 23: 136}

with open(ART, 'rb') as f:
    hd = f.read(32); jb = struct.unpack('<Q', hd[8:16])[0]; f.seek(32)
    hdr = json.loads(f.read(jb))
objs = {o['id']: o for o in hdr['objects']}
binds = hdr['bindings']

# GGUF tensor table
g = open(GGUF, 'rb')
g.read(4); g.read(4); n_tensors = struct.unpack('<Q', g.read(8))[0]; n_kv = struct.unpack('<Q', g.read(8))[0]
def read_str(fh):
    n = struct.unpack('<Q', fh.read(8))[0]; return fh.read(n).decode('utf-8', 'replace')
def read_val(fh, t):
    if t == 0: return fh.read(1)
    if t == 1: return fh.read(1)
    if t == 2: return fh.read(2)
    if t == 3: return fh.read(2)
    if t == 4: return fh.read(4)
    if t == 5: return fh.read(4)
    if t == 6: return fh.read(4)
    if t == 7: return fh.read(1)
    if t == 8:
        n = struct.unpack('<Q', fh.read(8))[0]; return fh.read(n)
    if t == 9:
        et = struct.unpack('<I', fh.read(4))[0]; n = struct.unpack('<Q', fh.read(8))[0]
        return [read_val(fh, et) for _ in range(n)]
    if t in (10, 11, 12): return fh.read(8)
for _ in range(n_kv):
    read_str(g); t = struct.unpack('<I', g.read(4))[0]; read_val(g, t)
gguf_by_name = {}
for _ in range(n_tensors):
    name = read_str(g)
    nd = struct.unpack('<I', g.read(4))[0]
    dims = struct.unpack('<'+'Q'*nd, g.read(8*nd))
    qtype = struct.unpack('<I', g.read(4))[0]
    off = struct.unpack('<Q', g.read(8))[0]
    gguf_by_name[name] = (dims, qtype, GGUF_DATA + off)

targets = []
for name, v in binds.items():
    if not name.startswith('text/layers/') or not name.endswith('/gdn/z') or 'parts' in v:
        continue
    layer = int(name.split('/')[2])
    o = objs[v['object']]
    fmt = o.get('format')
    if fmt not in BLOCK:
        print(f'skip {name}: fmt {fmt}'); continue
    ncols = o.get('shape', [0, 0])[1]
    nrows = o.get('shape', [0, 0])[0]
    if ncols % 256 != 0 or nrows != 6144:
        print(f'skip {name}: shape {o["shape"]}'); continue
    bb = BLOCK[fmt]
    rowbytes = (ncols // 256) * bb
    src = gguf_by_name.get(f'blk.{layer}.attn_gate.weight')
    if src is None:
        print(f'skip {name}: no gguf src'); continue
    sdims, sqtype, soff = src
    g_rb = (sdims[0] // 256) * Q2B.get(sqtype, 0)
    if g_rb != rowbytes:
        print(f'skip {name}: gguf rowbytes {g_rb} != artifact {rowbytes}'); continue
    seg_base = ART_HDR + o['offset']
    targets.append((name, seg_base, rowbytes, bb, soff))
    print(f'target {name}: base={seg_base} rowbytes={rowbytes} bb={bb} gguf_off={soff}')

print(f'{len(targets)} DIRECT z segments to patch')
if not targets:
    raise SystemExit('no targets')

DRY = len(sys.argv) > 1 and sys.argv[1] == '--dry'
with open(ART, 'r+b') as f:
    mm = mmap.mmap(f.fileno(), 0)
    for name, seg_base, rowbytes, bb, soff in targets:
        block_bytes = 128 * rowbytes
        start = seg_base
        before = hashlib.md5(mm[start:start+6144*rowbytes]).hexdigest()
        blocks = [bytes(mm[start + b*block_bytes:start + (b+1)*block_bytes]) for b in range(48)]
        new = bytearray()
        for gb in range(48):
            b = 3 * (gb % 16) + (gb // 16)
            new += blocks[b]
        # verify against GGUF before writing
        g.seek(soff); gbuf = g.read(6144 * rowbytes)
        if bytes(new) != gbuf:
            print(f'  !! {name}: de-interleaved != GGUF, SKIP (do not corrupt)')
            continue
        if not DRY:
            mm[start:start+6144*rowbytes] = new
        after = hashlib.md5(bytes(mm[start:start+6144*rowbytes])).hexdigest()
        print(f'  {name}: before={before[:12]} after={after[:12]} {"(written)" if not DRY else "(dry)"}')
    if not DRY:
        mm.flush()
    mm.close()
print('DRY RUN' if DRY else 'PATCH DONE')
