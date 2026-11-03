# Patch the artifact's GDN value/z/convolution to grouped value-head order.
#
# Root cause (2026-10-27): our converter sliced gdn/value, gdn/z and the
# convolution value segment straight from GGUF (tiled value-head order), while
# a_projection/b_projection/a_log/dt_bias were already untiled to grouped order
# elsewhere. The engine's GDN kernels pair value head vh with key head vh/3
# (grouped semantics, FoldGeometry<48,16,48>), so tiled rows are misassigned.
# Official converter (iamwavecut gguf_blocks.py) applies untiled_rows to all of
# value/z/conv-v; we replicate that here at the artifact level so the engine is
# unaffected.
#
#   tiled -> grouped permutation P: grouped head h sits at tiled position
#   (h % per_key) * key_heads + h // per_key  = (h % 3) * 16 + h // 3
#   new row h (grouped) := old row P[h] (tiled)
#
# Safety: dry-run (no -w) only prints. With -w it mmaps and rewrites in place,
# but first backs the whole file up to <ART>.bak_vhead_untile.
import struct, json, sys, os, shutil

ART = r'E:\ninfer-models\qwen3_8_27b_gsq_iq3s.ninfer'
GGUF = r'S:\NLP自然语言\Qwen3.8-27B-GSQ-RCO-IQ3_S.gguf'
ART_HDR = 249856
GGUF_DATA = 10994848
PER_KEY, KEY_HEADS = 3, 16
P = [(h % PER_KEY) * KEY_HEADS + h // PER_KEY for h in range(48)]

# ---- GGUF parse (for verification only)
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
    gg[name] = (dims, qtype, GGUF_DATA + off)
gguf_by_name = {n: (d, q, off) for n, (d, q, off) in gg.items()}

# ---- artifact parse
a = open(ART, 'rb')
hd = a.read(32); jb = struct.unpack('<Q', hd[8:16])[0]; a.seek(32)
hdr = json.loads(a.read(jb))
objs = {o['id']: o for o in hdr['objects']}
binds = hdr['bindings']
BLOCK = {'gguf_iq4_xs': 136, 'gguf_iq2_xs': 74, 'gguf_iq2_xxs': 66, 'gguf_iq2_s': 82,
         'gguf_iq3_s': 110, 'gguf_iq3_xxs': 98, 'gguf_iq4_nl': 144, 'gguf_q4_k': 144,
         'gguf_q8_0': 34, 'gguf_q2_k': 84}
Q2B = {10: 84, 11: 110, 12: 144, 13: 176, 14: 210, 16: 66, 17: 74, 18: 98,
       19: 50, 20: 144, 21: 110, 22: 82, 23: 136, 29: 56}

def obj_of(v):
    if 'parts' in v:
        p = v['parts'][0]; o = objs[p['object']]
        start_row = p['range'][0] // o['shape'][1]
        nrows = (p['range'][1] - p['range'][0]) // o['shape'][1]
        return o, start_row, nrows
    o = objs[v['object']]
    return o, 0, o['shape'][0]

def bf16(buf):
    import numpy as np
    u = np.frombuffer(buf, dtype='<u2').astype('<u4')
    return (u << np.uint32(16)).view('<f4')

def read_row(o, start_row, r, fmt, ncols):
    rb = (ncols // 256) * BLOCK[fmt]
    a.seek(ART_HDR + o['offset'] + (start_row + r) * rb)
    return a.read(rb)

def check_value_z(layer, field, gname, base):
    """Confirm current artifact rows are tiled == GGUF base+row, and that
    untile target (row=h -> GGUF base+P[h]*128+lane) matches what we will write."""
    name = f'text/layers/{layer}/gdn/{field}'
    v = binds[name]; o, start_row, nrows = obj_of(v)
    fmt = o['format']; ncols = o['shape'][1]
    if fmt not in BLOCK:
        print(f'  L{layer} {field}: skip fmt={fmt}')
        return
    sdims, sqt, soff = gguf_by_name.get(f'blk.{layer}.{gname}')
    # GGUF cols (ne0)
    ggcols = sdims[0]
    gg_rb = (ggcols // 256) * Q2B.get(sqt, 0)
    art_rb = (ncols // 256) * BLOCK[fmt]
    if gg_rb != art_rb:
        print(f'  L{layer} {field}: ROWBYTES art={art_rb} gguf={gg_rb} qtype={sqt}; skip')
        return
    seq_ok = unt_ok = 0
    for r in range(0, nrows, 37):  # sample
        A = read_row(o, start_row, r, fmt, ncols)
        g.seek(soff + (base + r) * gg_rb); G = g.read(gg_rb)
        if A == G: seq_ok += 1
        gh, lane = r // 128, r % 128
        g.seek(soff + (base + P[gh] * 128 + lane) * gg_rb); G2 = g.read(gg_rb)
        if A == G2: unt_ok += 1
    print(f'  L{layer} {field}: sampled {nrows//37} rows seq_match={seq_ok} untile_match={unt_ok} (should be seq>unt)')

def check_conv(layer):
    name = f'text/layers/{layer}/gdn/convolution'
    v = binds[name]; o, start_row, nrows = obj_of(v)
    ncols = o['shape'][1]
    if o['format'] != 'bf16':
        print(f'  L{layer} conv: fmt={o["format"]} skip'); return
    sdims, sqt, soff = gguf_by_name.get(f'blk.{layer}.ssm_conv1d.weight')
    if sqt != 0:
        print(f'  L{layer} conv: gguf qtype={sqt} (expect F32)'); return
    # art [4, 10240] bf16, gguf [4, 10240] f32. tap t row: art[t*(10240)*2] ...
    a.seek(ART_HDR + o['offset'] + start_row * ncols * 2)
    art = bf16(a.read(4 * ncols * 2)).reshape(4, ncols).astype(np_f64 := __import__('numpy').float64)
    g.seek(soff)
    lin = __import__('numpy').frombuffer(g.read(4 * 10240 * 4), dtype='<f4')
    ggf = lin.reshape(10240, 4).T  # [tap, channel]  (dims=(4,10240) -> ne0=4 taps? see earlier verdict: tap-major)
    # earlier verdict used reshape(10240,4).T successfully
    for t in range(1):
        v_seq = max(abs(float(art[t, 4096+c]) - float(ggf[t, 4096+c])) for c in range(0, 6144, 41))
        v_unt = max(abs(float(art[t, 4096+c]) - float(ggf[t, 4096 + P[(c)//128]*128 + c%128])) for c in range(0, 6144, 41))
        print(f'  L{layer} conv tap{t}: v_seq={v_seq:.2e} v_untile={v_unt:.2e}')

print('=== Current (pre-patch) tiled state ===')
for L in (0, 1, 12, 60):
    check_value_z(L, 'value', 'attn_qkv.weight', 4096)
    check_value_z(L, 'z', 'attn_gate.weight', 0)
    check_conv(L)

write = '-w' in sys.argv
if not write:
    print('\n(dry-run; pass -w to write)')
    sys.exit(0)

# ---- backup
bak = ART + '.bak_vhead_untile'
if not os.path.exists(bak):
    print(f'backup {ART} -> {bak} ...')
    shutil.copy2(ART, bak)
else:
    print(f'backup exists: {bak} (reusing)')

# ---- rewrite value/z rows grouped
print('\n=== Rewriting ===')
def rewrite_rows(field, gname, base):
    """Rewrite every value/z segment: new row h = old row P[h] (grouped)."""
    import numpy as np
    for layer in range(64):
        name = f'text/layers/{layer}/gdn/{field}'
        if name not in binds:
            continue
        v = binds[name]; o, start_row, nrows = obj_of(v)
        fmt = o['format']; ncols = o['shape'][1]
        if fmt not in BLOCK:
            continue
        rb = (ncols // 256) * BLOCK[fmt]
        # read all rows tiled
        rows = []
        for r in range(nrows):
            rows.append(read_row(o, start_row, r, fmt, ncols))
        # build grouped buffer: new[h] = old[P[h//128]*128 + h%128]
        newbuf = bytearray(nrows * rb)
        for h in range(nrows):
            src = rows[P[h // 128] * 128 + (h % 128)]
            newbuf[h*rb:(h+1)*rb] = src
        # write back
        with open(ART, 'r+b') as fw:
            fw.seek(ART_HDR + o['offset'] + start_row * rb)
            fw.write(bytes(newbuf))
        print(f'  L{layer:2d} {field}: rewrote {nrows} rows ({nrows*rb/1e6:.1f} MB)')

def rewrite_conv():
    """Rewrite convolution v segment columns: new v-col c = old v-col P[c//128]*128+c%128."""
    import numpy as np
    for layer in range(64):
        name = f'text/layers/{layer}/gdn/convolution'
        if name not in binds:
            continue
        v = binds[name]; o, start_row, nrows = obj_of(v)
        ncols = o['shape'][1]
        if o['format'] != 'bf16':
            continue
        a.seek(ART_HDR + o['offset'] + start_row * ncols * 2)
        buf = a.read(4 * ncols * 2)
        arr = np.frombuffer(buf, dtype='<u2').copy().reshape(4, ncols)
        # swap v segment: for col c in 4096..10240: new[c] = old[4096 + P[(c-4096)//128]*128 + (c-4096)%128]
        dst = arr[:, 4096:10240].copy()  # [4,6144] currently tiled
        for c in range(6144):
            gh, lane = c // 128, c % 128
            arr[:, 4096 + c] = dst[:, P[gh] * 128 + lane]
        with open(ART, 'r+b') as fw:
            fw.seek(ART_HDR + o['offset'] + start_row * ncols * 2)
            fw.write(arr.tobytes())
        print(f'  L{layer:2d} conv: rewrote v segment')

rewrite_rows('value', 'attn_qkv.weight', 4096)
rewrite_rows('z', 'attn_gate.weight', 0)
rewrite_conv()
print('\nDone.')