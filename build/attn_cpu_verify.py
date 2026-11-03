# CPU attention 对拍 (T=1 prefill, 无历史): layer3 attn.
# x -> rmsnorm(attn_norm) -> q/k/v/gate proj -> rmsnorm(q/k) -> rope -> attn(single token) -> output proj
# 引擎 dump: attn-in = mixer 输入 x; attn = mixer 输出 (x + o_proj@a)
import struct, numpy as np, json

ART = r'E:\ninfer-models\qwen3_8_27b_gsq_iq3s.ninfer'
HDR = 249856
data = open(ART, 'rb').read()
with open(ART, 'rb') as f:
    hd = f.read(32); jb = struct.unpack('<Q', hd[8:16])[0]; f.seek(32)
    hdr = json.loads(f.read(jb))
binds = hdr['bindings']
objmap = {o['id']: o for o in hdr['objects']}
def obj_of(bk):
    v = binds[bk]
    if 'parts' in v:
        p = v['parts'][0]; o = objmap[p['object']]
        shape = o['shape']; fmt = o['format']
        row_elems = shape[1]
        start_row = p['range'][0] // row_elems
        nrows = (p['range'][1] - p['range'][0]) // row_elems
        blockbytes = {'gguf_iq4_xs': 136, 'gguf_iq2_xs': 74, 'gguf_iq2_xxs': 66,
                      'gguf_iq2_s': 82, 'gguf_iq3_s': 110, 'gguf_iq3_xxs': 98,
                      'gguf_q4_k': 144}.get(fmt, 0)
        rowbytes = (row_elems // 256) * blockbytes
        return o['offset'] + start_row * rowbytes, (nrows, row_elems), fmt
    o = objmap[v['object']]
    return o['offset'], o['shape'], o['format']

def h2f(u): return struct.unpack('<e', struct.pack('<H', u))[0]
TABLE4 = np.array([-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113], dtype=np.int8)
iq2s   = [int(x) for x in np.frombuffer(open('iq2s_grid.bin','rb').read(), dtype='<u8')]
iq2xs  = [int(x) for x in np.frombuffer(open('iq2xs_grid.bin','rb').read(), dtype='<u8')]
iq2xxs = [int(x) for x in np.frombuffer(open('iq2xxs_grid.bin','rb').read(), dtype='<u8')]
iq3s   = [int(x) for x in np.frombuffer(open('iq3s_grid.bin','rb').read(), dtype='<u4')]
iq3xxs = [int(x) for x in np.frombuffer(open('iq3xxs_grid.bin','rb').read(), dtype='<u4')]
def ksigns(v): return v ^ ((v.bit_count() & 1) << 7)
def neg_bytes(g32, bits):
    ones = ((bits & 0xF) * 0x00204081) & 0x01010101
    r = ((g32 ^ (ones * 0xFF)) + ones) & 0xFFFFFFFF
    return [(r >> (8*e)) & 0xFF for e in range(4)]
def grid_bytes(g):
    b = [(g >> (8*e)) & 0xFF for e in range(4)]
    return [x-256 if x >= 128 else x for x in b]
def deq_iq2xxs_block(b0):
    d = h2f(struct.unpack('<H', b0[0:2])[0]); out = np.zeros(256, np.float32)
    for u in range(8):
        idx = struct.unpack('<I', b0[2+8*u:6+8*u])[0]; aux = struct.unpack('<I', b0[6+8*u:10+8*u])[0]
        f0 = d*(0.5+float(aux >> 28))*0.25; base = u*32
        for l in range(4):
            g = iq2xxs[(idx >> (8*l)) & 0xFF]; gx = g & 0xFFFFFFFF; gy = g >> 32
            sg = ksigns((aux >> (7*l)) & 0x7F); w0 = neg_bytes(gx, sg); w1 = neg_bytes(gy, sg >> 4)
            for e in range(4):
                a = w0[e]; out[base+8*l+e] = float(a if a < 128 else a-256)*f0
                a = w1[e]; out[base+8*l+4+e] = float(a if a < 128 else a-256)*f0
    return out
def deq_iq3s_block(b0):
    d = h2f(struct.unpack('<H', b0[0:2])[0]); out = np.zeros(256, np.float32)
    qs = b0[2:66]; qh = b0[66:74]; signs = b0[74:106]; scales = b0[106:110]
    for ib32 in range(0, 8, 2):
        db1 = d * (1 + 2*(scales[ib32//2] & 0xf)); db2 = d * (1 + 2*(scales[ib32//2] >> 4))
        for l in range(4):
            g1 = grid_bytes(iq3s[qs[2*l+0] | ((qh[0] << (8-2*l)) & 256)])
            g2 = grid_bytes(iq3s[qs[2*l+1] | ((qh[0] << (7-2*l)) & 256)])
            for j in range(4):
                out[ib32*32+8*l+j+0] = db1 * g1[j] * (-1.0 if signs[l] & (1<<j) else 1.0)
                out[ib32*32+8*l+j+4] = db1 * g2[j] * (-1.0 if signs[l] & (1<<(j+4)) else 1.0)
        for l in range(4):
            g1 = grid_bytes(iq3s[qs[8+2*l+0] | ((qh[1] << (8-2*l)) & 256)])
            g2 = grid_bytes(iq3s[qs[8+2*l+1] | ((qh[1] << (7-2*l)) & 256)])
            for j in range(4):
                out[ib32*32+8*l+j+0] = db2 * g1[j] * (-1.0 if signs[4+l] & (1<<j) else 1.0)
                out[ib32*32+8*l+j+4] = db2 * g2[j] * (-1.0 if signs[4+l] & (1<<(j+4)) else 1.0)
        qs = qs[16:]; qh = qh[2:]; signs = signs[8:]
    return out
DEQF = {'gguf_iq2_xxs': deq_iq2xxs_block, 'gguf_iq3_s': deq_iq3s_block}
BB = {'gguf_iq2_xxs': 66, 'gguf_iq3_s': 110}
def matmul_quant(off, rows, k, fmt, hcol):
    blockbytes = BB[fmt]; deqfn = DEQF[fmt]
    out = np.zeros(rows, np.float32); nblk = k // 256
    for r in range(rows):
        rowoff = off + r*nblk*blockbytes; acc = 0.0
        for bb in range(nblk):
            b0 = data[HDR+rowoff+bb*blockbytes : HDR+rowoff+(bb+1)*blockbytes]
            acc += float(np.dot(deqfn(b0), hcol[bb*256:(bb+1)*256]))
        out[r] = acc
    return out
def read_bf16_obj(off, n):
    u = np.frombuffer(data[HDR+off:HDR+off+n*2], dtype='<u2').astype('<u4')
    return (u << np.uint32(16)).view('<f4').copy()
def cos(a, b):
    a = np.asarray(a, np.float64).ravel(); b = np.asarray(b, np.float64).ravel()
    return float(np.dot(a, b)/max(np.sqrt(np.dot(a, a))*np.sqrt(np.dot(b, b)), 1e-30))

D = open('layers_fix.bin','rb').read()
def get_dump(tag, l):
    pos = 0
    while pos+72 <= len(D):
        h2 = struct.unpack('<18i', D[pos:pos+72]); d, ll, tt = h2[15], h2[16], h2[17]
        t2 = D[pos:pos+15].split(b'\0')[0].decode('ascii','replace')
        if t2 == tag and ll == l:
            u = np.frombuffer(D[pos+72:pos+72+d*tt*2], dtype='<u2').astype('<u4')
            return (u << np.uint32(16)).view('<f4').reshape(tt, d).squeeze(0)
        pos += 72 + d*tt*2
    raise KeyError((tag, l))

layer = 3
x_in = get_dump('attn-in', layer).astype(np.float32)
x_out = get_dump('attn', layer).astype(np.float32)
print('layer', layer, 'attn input/output loaded')
# 1) input_norm (unit_offset) -> h
an_off, an_sh, _ = obj_of(f'text/layers/{layer}/input_norm')
anw = read_bf16_obj(an_off, 5120)
inv = 1.0/np.sqrt(np.mean(x_in.astype(np.float64)**2) + 1e-6)
h = x_in.astype(np.float32) * float(inv) * (anw + 1.0)
# 2) q/k/v/gate proj
q_off, q_sh, q_fmt = obj_of(f'text/layers/{layer}/attention/query')
k_off, k_sh, k_fmt = obj_of(f'text/layers/{layer}/attention/key')
v_off, v_sh, v_fmt = obj_of(f'text/layers/{layer}/attention/value')
g_off, g_sh, g_fmt = obj_of(f'text/layers/{layer}/attention/gate')
q = matmul_quant(q_off, q_sh[0], 5120, q_fmt, h)
k = matmul_quant(k_off, k_sh[0], 5120, k_fmt, h)
v = matmul_quant(v_off, v_sh[0], 5120, v_fmt, h)
gate = matmul_quant(g_off, g_sh[0], 5120, g_fmt, h)
print('q/k/v/gate ranges:', q.min(), q.max(), k.min(), k.max(), v.min(), v.max(), gate.min(), gate.max())
print('q_sh', q_sh, 'k_sh', k_sh, 'v_sh', v_sh, 'g_sh', g_sh)
# 3) rmsnorm q/k (unit_offset=true) -> qn/kn
qn_off, qn_sh, _ = obj_of(f'text/layers/{layer}/attention/query_norm')
kn_off, kn_sh, _ = obj_of(f'text/layers/{layer}/attention/key_norm')
qnw = read_bf16_obj(qn_off, qn_sh[0])
knw = read_bf16_obj(kn_off, kn_sh[0])
Hq, Hkv, D = 24, 4, 256
qm = q.reshape(Hq, D).astype(np.float64)      # [24,256]
km = k.reshape(Hkv, D).astype(np.float64)     # [4,256]
vm = v.reshape(Hkv, D).astype(np.float64)
gm = gate.reshape(Hq, D).astype(np.float64)
def rmsnorm_unit(x, w):
    inv = 1.0/np.sqrt(np.mean(x**2, axis=1, keepdims=True) + 1e-6)
    return x * inv * (w + 1.0)
qn = rmsnorm_unit(qm, qnw.astype(np.float64))
kn = rmsnorm_unit(km, knw.astype(np.float64))
print('qn range', qn.min(), qn.max())
a = np.zeros((Hq, D), np.float64)
for h in range(Hq):
    hkv = h // (Hq // Hkv)
    # T=1, position 0: softmax over the single current key is exactly 1.
    a[h] = vm[hkv]
a *= 1.0/(1.0+np.exp(-gm))  # engine ops::sigmoid_mul(gate, a)
# 6) output projection and residual
o_off, o_sh, o_fmt = obj_of(f'text/layers/{layer}/attention/output')
a_flat = (a.astype(np.float32)).ravel()
out = matmul_quant(o_off, o_sh[0], 6144, o_fmt, a_flat)
x_after = x_in.astype(np.float32) + out
print('cos(x_after_cpu, x_out) =', cos(x_after, x_out))
print('x_after CPU[0:8]:', x_after[:8])
print('x_out ENG[0:8]:', x_out[:8])
