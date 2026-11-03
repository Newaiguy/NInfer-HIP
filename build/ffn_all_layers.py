# CPU 全 64 层 FFN 验证: 输入 = 引擎 mixer dump (gdn/attn), 输出对拍引擎 mlp dump.
# 每层: x -> rmsnorm(post_attention_norm, +1) -> gate/up(IQ2) -> silu(gate)*up -> down(IQ2_S) -> x+down
import struct, numpy as np, json

ART = r'E:\ninfer-models\qwen3_8_27b_gsq_iq3s.ninfer'
HDR = 249856
data = open(ART, 'rb').read()
DUMP = 'layers_dump.bin'
D = open(DUMP, 'rb').read()

# ---- artifact bindings ----
with open(ART, 'rb') as f:
    hd = f.read(32); jb = struct.unpack('<Q', hd[8:16])[0]; f.seek(32)
    hdr = json.loads(f.read(jb))
payload_start = (32 + jb + 4095) // 4096 * 4096
binds = hdr['bindings']
objmap = {o['id']: o for o in hdr['objects']}

def obj_of(bindkey):
    oid = binds[bindkey]['object']
    o = objmap[oid]
    return o['offset'], o['bytes'], o['shape'], o['format']

# ---- grids ----
iq2s = [int(x) for x in np.frombuffer(open('iq2s_grid.bin', 'rb').read(), dtype='<u8')]
iq2xs = [int(x) for x in np.frombuffer(open('iq2xs_grid.bin', 'rb').read(), dtype='<u8')]
iq2xxs = [int(x) for x in np.frombuffer(open('iq2xxs_grid.bin', 'rb').read(), dtype='<u8')]

def h2f(u): return struct.unpack('<e', struct.pack('<H', u))[0]
def ksigns(v): return v ^ ((v.bit_count() & 1) << 7)
def neg_bytes(g32, bits):
    ones = ((bits & 0xF) * 0x00204081) & 0x01010101
    r = ((g32 ^ (ones * 0xFF)) + ones) & 0xFFFFFFFF
    return [(r >> (8 * e)) & 0xFF for e in range(4)]

def deq_iq2xs_block(b0):
    d = h2f(struct.unpack('<H', b0[0:2])[0]); out = np.zeros(256, np.float32)
    for u in range(8):
        sc = b0[66+u]; f0 = d*(0.5+float(sc & 0xF))*0.25; f1 = d*(0.5+float(sc >> 4))*0.25
        q01 = struct.unpack('<I', b0[2+8*u:6+8*u])[0]; q23 = struct.unpack('<I', b0[6+8*u:10+8*u])[0]
        vals = np.zeros(32, np.float32)
        for l in range(4):
            q = ((q01 if l < 2 else q23) >> (16*(l & 1))) & 0xFFFF
            g = iq2xs[q & 511]; gx = g & 0xFFFFFFFF; gy = g >> 32
            sg = ksigns(q >> 9)
            w0 = neg_bytes(gx, sg); w1 = neg_bytes(gy, sg >> 4)
            for e in range(4):
                a = w0[e]; vals[8*l+e] = float(a if a < 128 else a-256)
                a = w1[e]; vals[8*l+4+e] = float(a if a < 128 else a-256)
        out[u*32:u*32+16] = vals[:16]*f0
        out[u*32+16:u*32+32] = vals[16:]*f1
    return out

def deq_iq2xxs_block(b0):
    d = h2f(struct.unpack('<H', b0[0:2])[0]); out = np.zeros(256, np.float32)
    for u in range(8):
        idx = struct.unpack('<I', b0[2+8*u:6+8*u])[0]; aux = struct.unpack('<I', b0[6+8*u:10+8*u])[0]
        f0 = d*(0.5+float(aux >> 28))*0.25; base = u*32
        vals = np.zeros(32, np.float32)
        for l in range(4):
            g = iq2xxs[(idx >> (8*l)) & 0xFF]; gx = g & 0xFFFFFFFF; gy = g >> 32
            sg = ksigns((aux >> (7*l)) & 0x7F)
            w0 = neg_bytes(gx, sg); w1 = neg_bytes(gy, sg >> 4)
            for e in range(4):
                a = w0[e]; vals[8*l+e] = float(a if a < 128 else a-256)
                a = w1[e]; vals[8*l+4+e] = float(a if a < 128 else a-256)
        out[u*32:(u+1)*32] = vals*f0
    return out

def deq_iq2s_block(b0):
    d = h2f(struct.unpack('<H', b0[0:2])[0]); out = np.zeros(256, np.float32)
    for u in range(8):
        sc = b0[74+u]; f0 = d*(0.5+float(sc & 0xF))*0.25; f1 = d*(0.5+float(sc >> 4))*0.25
        qs = struct.unpack('<I', b0[2+4*u:6+4*u])[0]; sg = struct.unpack('<I', b0[34+4*u:38+4*u])[0]
        qh = b0[66+u]
        vals = np.zeros(32, np.float32)
        for l in range(4):
            idx = ((qs >> (8*l)) & 0xFF) | ((qh << (8-2*l)) & 0x300)
            g = iq2s[idx]; gx = g & 0xFFFFFFFF; gy = g >> 32
            w0 = neg_bytes(gx, sg >> (8*l)); w1 = neg_bytes(gy, sg >> (8*l+4))
            for e in range(4):
                a = w0[e]; vals[8*l+e] = float(a if a < 128 else a-256)
                a = w1[e]; vals[8*l+4+e] = float(a if a < 128 else a-256)
        out[u*32:u*32+16] = vals[:16]*f0
        out[u*32+16:u*32+32] = vals[16:]*f1
    return out

def matmul_quant(off, rows, k, blockbytes, deqfn, hcol):
    """W[rows,k] quant @ hcol[k] -> [rows]"""
    out = np.zeros(rows, np.float32); nblk = k // 256
    for r in range(rows):
        rowoff = off + r*nblk*blockbytes; acc = 0.0
        for bb in range(nblk):
            b0 = data[HDR+rowoff+bb*blockbytes : HDR+rowoff+(bb+1)*blockbytes]
            acc += np.dot(deqfn(b0), hcol[bb*256:(bb+1)*256])
        out[r] = acc
    return out

def read_bf16_obj(off, n):
    u = np.frombuffer(data[HDR+off:HDR+off+n*2], dtype='<u2').astype('<u4')
    return (u << np.uint32(16)).view('<f4').copy()

# ---- dump 解析 ----
def parse_dump():
    pos = 0; recs = {}
    while pos + 72 <= len(D):
        hdr = struct.unpack('<18i', D[pos:pos+72]); d, l, t = hdr[15], hdr[16], hdr[17]
        tag = D[pos:pos+15].split(b'\x00')[0].decode('ascii', 'replace')
        recs[(tag, l, t)] = (d, pos+72)
        pos += 72 + d*t*2
    return recs
RECS = parse_dump()

def dump_cols(tag, l, t):
    d, p = RECS[(tag, l, t)]
    u = np.frombuffer(D[p:p+d*t*2], dtype='<u2').astype('<u4')
    return (u << np.uint32(16)).view('<f4').reshape(t, d)  # [t][d]

def cos(a, b):
    a = a.ravel().astype(np.float64); b = b.ravel().astype(np.float64)
    return float(np.dot(a, b)/max(np.sqrt(np.dot(a, a))*np.sqrt(np.dot(b, b)), 1e-30))

def ffn_layer_sample(layer, t, sample_rows=256):
    """CPU FFN for one layer on sampled output rows. input = engine mixer dump."""
    pan_off, pan_n, _, _ = obj_of(f'text/layers/{layer}/post_attention_norm')
    gu_off, gu_n, gu_shape, _ = obj_of(f'text/layers/{layer}/mlp/gate')
    up_off, up_n, up_shape, _ = obj_of(f'text/layers/{layer}/mlp/up')
    dw_off, dw_n, dw_shape, _ = obj_of(f'text/layers/{layer}/mlp/down')
    n = gu_shape[0]; k = gu_shape[1]
    mix_tag = 'attn' if layer in (3,7,11,15,19,23,27,31,35,39,43,47,51,55,59,63) else 'gdn'
    x = dump_cols(mix_tag, layer, t).astype(np.float64)
    pan = read_bf16_obj(pan_off, k)
    eps = 1e-6
    inv = 1.0/np.sqrt(np.mean(x*x, axis=1, keepdims=True) + eps)
    h = (x * inv * (pan + 1.0)).astype(np.float32)
    idx = np.linspace(0, 5119, sample_rows, dtype=int)
    out = np.zeros((t, sample_rows), np.float32)
    # gate/up: 每行 20 blocks. down: 每行 68 blocks (17408/256)
    for ti in range(t):
        gate = np.zeros(n, np.float32); up = np.zeros(n, np.float32)
        for r in range(n):
            rowoff = gu_off + r*20*74; acc = 0.0
            for bb in range(20):
                b0 = data[HDR+rowoff+bb*74 : HDR+rowoff+(bb+1)*74]
                acc += np.dot(deq_iq2xs_block(b0), h[ti][bb*256:(bb+1)*256])
            gate[r] = acc
            rowoff = up_off + r*20*66; acc = 0.0
            for bb in range(20):
                b0 = data[HDR+rowoff+bb*66 : HDR+rowoff+(bb+1)*66]
                acc += np.dot(deq_iq2xxs_block(b0), h[ti][bb*256:(bb+1)*256])
            up[r] = acc
        act = gate/(1+np.exp(-gate))*up
        for si, r in enumerate(idx):
            rowoff = dw_off + r*68*82; acc = 0.0
            for bb in range(68):
                b0 = data[HDR+rowoff+bb*82 : HDR+rowoff+(bb+1)*82]
                acc += np.dot(deq_iq2s_block(b0), act[bb*256:(bb+1)*256])
            out[ti, si] = x[ti, r] + acc
    eng = dump_cols('mlp', layer, t)[:, idx]
    return cos(out, eng), np.abs(out-eng).max()

# ---- 全 64 层 prefill T=7 (抽样 256 行) ----
print('--- 全 64 层 prefill T=7 (抽样256行) ---')
fails = []
for layer in range(64):
    c, dm = ffn_layer_sample(layer, 7)
    flag = 'OK ' if c > 0.99 else 'FAIL'
    if c <= 0.99: fails.append((layer, c, dm))
    if layer < 8 or c <= 0.99:
        print(f'  layer{layer:2d}: cos={c:.5f} diffmax={dm:.4f} {flag}')
print('fail layers:', [(l, round(c,4)) for l, c, _ in fails] if fails else 'NONE — 全部 64 层 FFN 通过')
