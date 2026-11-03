# Comprehensive scan: EVERY text/layers binding vs its GGUF source.
# Covers gdn/*, attention/*, mlp/*, input_norm, post_attention_norm.
# Row extraction patterns:
#   full  : gguf rows [0, n)
#   qkv q/k/v : attn_qkv rows [0,2048)/[2048,4096)/[4096,10240)
#   qhalf/ghalf : attn_q rows interleaved q-blocks / gate-blocks
import struct, json, re
ART = r'E:\ninfer-models\qwen3_8_27b_gsq_iq3s.ninfer'
GGUF = r'S:\NLP自然语言\Qwen3.8-27B-GSQ-RCO-IQ3_S.gguf'
ART_HDR = 249856
GGUF_DATA = 10994848
BLOCK = {'gguf_iq4_xs': 136, 'gguf_iq2_xs': 74, 'gguf_iq2_xxs': 66, 'gguf_iq2_s': 82,
         'gguf_iq3_s': 110, 'gguf_iq4_nl': 144, 'gguf_q4_k': 144, 'gguf_q8_0': 34,
         'gguf_iq1_s': 50, 'gguf_iq1_m': 56, 'gguf_iq3_xxs': 98, 'gguf_q2_k': 84}
Q2B = {10: 84, 11: 110, 12: 144, 13: 176, 14: 210, 16: 66, 17: 74, 18: 98,
       19: 50, 20: 144, 21: 110, 22: 82, 23: 136, 29: 56}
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
a = open(ART, 'rb')
def get_obj(v):
    if 'parts' in v:
        p = v['parts'][0]; return objs[p['object']], p['range'][0], p['range'][1], 'PARTS'
    return objs[v['object']], 0, 0, 'DIRECT'

diffs = []
def check(name, gname, ex, L):
    src = gguf_by_name.get(f'blk.{L}.{gname}')
    v = binds.get(name)
    if src is None or v is None:
        return
    sdims, sqtype, soff = src
    gcols, grows = sdims[0], sdims[1] if len(sdims) > 1 else 1
    o, r0, r1, bt = get_obj(v)
    fmt = o.get('format'); shape = o['shape']
    if fmt not in BLOCK:
        if 'norm' in name or gname.endswith('_norm.weight'):
            # bf16 artifact vs F32 GGUF (qtype 0): compare upcast values
            n = shape[0]
            if bt == 'PARTS': return
            astart = ART_HDR + o['offset']
            a.seek(astart); ab = a.read(n*2)
            if sqtype == 0:
                # GGUF F32, nelem = sdims[0]
                gnelem = sdims[0]
                g.seek(soff); gb = g.read(gnelem*4)
                import numpy as np
                au = np.frombuffer(ab, dtype='<u2').astype('<u4')
                a32 = (au << np.uint32(16)).view('<f4').astype(np.float64)
                g32 = np.frombuffer(gb, dtype='<f4').astype(np.float64)
                if a32.size != g32.size:
                    diffs.append((name, 'NORM size', f'art={a32.size} gguf={g32.size}')); return
                # relative compare
                diff = np.max(np.abs(a32 - g32)) / (np.max(np.abs(g32)) + 1e-12)
                if diff > 1e-3:
                    diffs.append((name, 'NORM value', f'rel_diff={diff:.2e}')); return
            else:
                g.seek(soff); gb = g.read(sdims[0]*2)
                if ab != gb:
                    diffs.append((name, 'NORM bytes', gname)); return
            return
        return
    ancols = shape[1]; areb = (ancols // 256) * BLOCK[fmt]
    if bt == 'PARTS':
        anrows = (r1 - r0) // ancols; astart = ART_HDR + o['offset'] + (r0 // ancols) * areb
    else:
        anrows = shape[0]; astart = ART_HDR + o['offset']
    greb = (gcols // 256) * Q2B.get(sqtype, 0)
    if greb != areb:
        diffs.append((name, 'ROWBYTES', f'art={areb} gguf={greb} qtype={sqtype}'))
        return
    def art_row(r):
        a.seek(astart + r*areb); return a.read(areb)
    def gg_row(r):
        g.seek(soff + r*greb); return g.read(greb)
    if ex == 'full':
        for r in range(min(anrows, grows, 64)):
            if art_row(r) != gg_row(r):
                diffs.append((name, 'FULL mismatch', f'fm_row={r} art={anrows} gguf={grows} qtype={sqtype}')); return
    elif ex == 'q' or ex == 'k' or ex == 'v':
        st = {'q': 0, 'k': 2048, 'v': 4096}[ex]
        for r in range(min(anrows, 128)):
            if art_row(r) != gg_row(st + r):
                diffs.append((name, f'QKV-{ex} mismatch', f'fm_row={r} (gguf {st+r}) qtype={sqtype}')); return
    elif ex in ('qhalf', 'ghalf'):
        add = 0 if ex == 'qhalf' else 2
        for r in range(min(anrows, 512)):
            kb = r // 128
            gr = (4*(kb//2) + (kb % 2) + add)*128 + (r % 128)
            if art_row(r) != gg_row(gr):
                diffs.append((name, 'Q/G mismatch', f'fm_art={r} gguf={gr} qtype={sqtype}')); return
    elif ex == 'alpha':
        # ssm_alpha [5120,48] -> art a_projection [48,5120]? compare stays
        for r in range(min(anrows, grows, 64)):
            if art_row(r) != gg_row(r):
                diffs.append((name, 'alpha mismatch', f'fm_row={r} qtype={sqtype}')); return

for name, v0 in list(binds.items()):
    if not name.startswith('text/layers/'):
        continue
    parts = name.split('/')
    if len(parts) != 5:  # text/layers/L/cat/field  (L may be multi-digit)
        continue
    # compact: text/layers/(\d+)/(\w+)/(\w+)
    m = re.match(r'text/layers/(\d+)/(\w+)/(\w+)', name)
    if not m: continue
    L = int(m.group(1)); cat = m.group(2); field = m.group(3)
    if cat == 'gdn':
        gmap = {'query': ('attn_qkv.weight', 'q'), 'key': ('attn_qkv.weight', 'k'),
                'value': ('attn_qkv.weight', 'v'), 'z': ('attn_gate.weight', 'full'),
                'output': ('ssm_out.weight', 'full'), 'convolution': ('ssm_conv1d.weight', 'full'),
                'a_projection': ('ssm_alpha.weight', 'full'), 'b_projection': ('ssm_beta.weight', 'full'),
                'norm': ('ssm_norm.weight', 'tiny'), 'a_log': ('ssm_a', 'tiny'), 'dt_bias': ('ssm_dt.bias', 'tiny')}
        sp = gmap.get(field)
        if sp: check(name, sp[0], sp[1], L)
    elif cat == 'attention':
        gmap = {'query': ('attn_q.weight', 'qhalf'), 'gate': ('attn_q.weight', 'ghalf'),
                'key': ('attn_k.weight', 'full'), 'value': ('attn_v.weight', 'full'),
                'output': ('attn_output.weight', 'full'),
                'query_norm': ('attn_q_norm.weight', 'tiny'), 'key_norm': ('attn_k_norm.weight', 'tiny')}
        sp = gmap.get(field)
        if sp: check(name, sp[0], sp[1], L)
    elif cat == 'mlp':
        gmap = {'gate': ('ffn_gate.weight', 'full'), 'up': ('ffn_up.weight', 'full'),
                'down': ('ffn_down.weight', 'full')}
        sp = gmap.get(field)
        if sp: check(name, sp[0], sp[1], L)
    elif cat in ('input_norm', 'post_attention_norm'):
        gs = 'attn_norm.weight' if cat == 'input_norm' else 'post_attention_norm.weight'
        check(name, gs, 'tiny', L)

print('total diffs:', len(diffs))
for d in diffs[:50]:
    print(' ', d)