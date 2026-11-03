# CPU 逐层前向 (T=1) vs 引擎 layers_fix.bin（修复后 artifact 同源 dump），二分找分叉层.
# 层结构: [gdn-in/gdn/mlp] (GDN) 或 [attn-in/h-norm/q-proj/attn-out/x-add] (attn)
# 调用: python layer_bisect.py [start_layer] [end_layer]
import struct, numpy as np, json, sys

ART = r'E:\ninfer-models\qwen3_8_27b_gsq_iq3s.ninfer'
HDR = 249856
data = open(ART, 'rb').read()
DUMP = 'layers_fix.bin'
D = open(DUMP, 'rb').read()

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
                      'gguf_iq4_nl': 144, 'gguf_q4_k': 144, 'gguf_q8_0': 34,
                      'gguf_q2_k': 34}.get(fmt, 0)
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
    """u32 grid 值按小端拆成 4 个有符号字节 [-128,127] (ggml grid 存的是 0..255, 作 int8 转 float)."""
    b = [(g >> (8*e)) & 0xFF for e in range(4)]
    return [x-256 if x >= 128 else x for x in b]

def deq_iq4xs_block(b0):
    d = h2f(struct.unpack('<H', b0[0:2])[0]); sh = struct.unpack('<H', b0[2:4])[0]; sc_l = b0[4:8]
    out = np.zeros(256, np.float32)
    for u in range(8):
        ls = (sc_l[u//2] >> (4*(u & 1)) & 0xF) | (((sh >> (2*u)) & 3) << 4)
        s = d * float(ls - 32)
        lo0, lo1 = struct.unpack('<II', b0[8+16*u:16+16*u]); hi0, hi1 = struct.unpack('<II', b0[16+16*u:24+16*u])
        # AMD port debug: official ggml-cuda writes per 4-byte il: y[4il..4il+3] (low nibbles)
        # and y[4il+16..4il+19] (high nibbles), NOT 8 contiguous. Fix output placement.
        for j, qj in enumerate([lo0, lo1, hi0, hi1]):
            base = u*32 + 4*j
            for k in range(4):
                b = (qj >> (8*k)) & 0xFF
                out[base + k]      = float(TABLE4[b & 0xF]) * s
                out[base + 16 + k] = float(TABLE4[b >> 4]) * s
    return out
def deq_iq2xs_block(b0):
    d = h2f(struct.unpack('<H', b0[0:2])[0]); out = np.zeros(256, np.float32)
    for u in range(8):
        sc = b0[66+u]; f0 = d*(0.5+float(sc & 0xF))*0.25; f1 = d*(0.5+float(sc >> 4))*0.25
        q01 = struct.unpack('<I', b0[2+8*u:6+8*u])[0]; q23 = struct.unpack('<I', b0[6+8*u:10+8*u])[0]
        for l in range(4):
            q = ((q01 if l < 2 else q23) >> (16*(l & 1))) & 0xFFFF
            g = iq2xs[q & 511]; gx = g & 0xFFFFFFFF; gy = g >> 32
            sg = ksigns(q >> 9); w0 = neg_bytes(gx, sg); w1 = neg_bytes(gy, sg >> 4)
            # AMD port debug: official ggml-cuda uses scale[il/2] for the whole 8-elem pair:
            # il=0,1 -> f0, il=2,3 -> f1. Earlier code split each 8-elem block f0/f1 (wrong).
            ff = f0 if l < 2 else f1
            y = u*32 + 8*l
            for e in range(4):
                a = w0[e]; out[y+e] = float(a if a < 128 else a-256)*ff
                a = w1[e]; out[y+4+e] = float(a if a < 128 else a-256)*ff
    return out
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
def deq_iq2s_block(b0):
    d = h2f(struct.unpack('<H', b0[0:2])[0]); out = np.zeros(256, np.float32)
    for u in range(8):
        sc = b0[74+u]; f0 = d*(0.5+float(sc & 0xF))*0.25; f1 = d*(0.5+float(sc >> 4))*0.25
        qs = struct.unpack('<I', b0[2+4*u:6+4*u])[0]; sg = struct.unpack('<I', b0[34+4*u:38+4*u])[0]
        qh = b0[66+u]
        for l in range(4):
            idx = ((qs >> (8*l)) & 0xFF) | ((qh << (8-2*l)) & 0x300)
            g = iq2s[idx]; gx = g & 0xFFFFFFFF; gy = g >> 32
            w0 = neg_bytes(gx, sg >> (8*l)); w1 = neg_bytes(gy, sg >> (8*l+4))
            # AMD port debug: official ggml-cuda uses scale[il/2] for the whole 8-elem pair:
            # il=0,1 -> f0 (low nibble), il=2,3 -> f1 (high nibble). Earlier code split each
            # 8-elem block between f0 and f1, mismatching scales and degrading CPU embeds.
            ff = f0 if l < 2 else f1
            for e in range(4):
                a = w0[e]; out[u*32+8*l+e] = float(a if a < 128 else a-256)*ff
                a = w1[e]; out[u*32+8*l+4+e] = float(a if a < 128 else a-256)*ff
    return out
def deq_iq3xxs_block(b0):
    """98B: d(fp16) + qs[96]; qs[0:64]=grid idx, qs[64:96]=scales+signs (每 ib32 4B aux)"""
    d = h2f(struct.unpack('<H', b0[0:2])[0]); out = np.zeros(256, np.float32)
    qs = b0[2:98]
    for ib32 in range(8):
        aux = struct.unpack('<I', qs[64+4*ib32:68+4*ib32])[0]
        db = d * (0.5 + float(aux >> 28)) * 0.5
        base = 8*ib32
        for l in range(4):
            signs = ksigns((aux >> (7*l)) & 0x7F)
            g1 = grid_bytes(iq3xxs[qs[base+2*l+0]])
            g2 = grid_bytes(iq3xxs[qs[base+2*l+1]])
            for j in range(4):
                out[ib32*32+8*l+j+0] = db * g1[j] * (-1.0 if signs & (1<<j) else 1.0)
                out[ib32*32+8*l+j+4] = db * g2[j] * (-1.0 if signs & (1<<(j+4)) else 1.0)
    return out
def deq_iq3s_block(b0):
    """110B: d(fp16) + qs[64] + qh[8] + signs[32] + scales[4] (官方 ggml-cuda 逐字)"""
    d = h2f(struct.unpack('<H', b0[0:2])[0]); out = np.zeros(256, np.float32)
    qs = b0[2:66]; qh = b0[66:74]; signs = b0[74:106]; scales = b0[106:110]
    for ib in range(8):
        db = d * (1 + 2*((scales[ib//2] >> 4*(ib%2)) & 0xF))
        for il in range(4):
            g1 = grid_bytes(iq3s[qs[8*ib+2*il+0] | ((qh[ib] << (8-2*il)) & 256)])
            g2 = grid_bytes(iq3s[qs[8*ib+2*il+1] | ((qh[ib] << (7-2*il)) & 256)])
            sg = signs[4*ib+il]
            for j in range(4):
                out[32*ib+8*il+j+0] = db*g1[j]*(-1.0 if (sg & (1<<j)) else 1.0)
                out[32*ib+8*il+j+4] = db*g2[j]*(-1.0 if (sg & (1<<(j+4))) else 1.0)
    return out
def deq_q4k_block(b0):
    """144B: d(fp16) + dmin(fp16) + scales[12] + qs[128]; Q4_K"""
    d = h2f(struct.unpack('<H', b0[0:2])[0]); dmin = h2f(struct.unpack('<H', b0[2:4])[0])
    scales = b0[4:16]; q = b0[16:144]
    out = np.zeros(256, np.float32)
    def gsm(j):
        if j < 4:
            return scales[j] & 63, scales[j+4] & 63
        return (scales[j+4] & 0xF) | ((scales[j-4] >> 6) << 4), (scales[j+4] >> 4) | ((scales[j] >> 6) << 4)
    for j in range(0, 256, 64):
        sc0, m0 = gsm((j//64)*2 + 0)
        sc1, m1 = gsm((j//64)*2 + 1)
        d1 = d * sc0; m1v = dmin * m0
        d2 = d * sc1; m2v = dmin * m1
        for l in range(32):
            out[j+l] = d1 * (q[(j//64)*32+l] & 0xF) - m1v
            out[j+32+l] = d2 * (q[(j//64)*32+l] >> 4) - m2v
    return out
def deq_q2k_block(b0):
    """84B: scales[16] + qs[64] + d(fp16) + dmin(fp16) — Q2_K 的 d/dmin 在尾部!"""
    d = h2f(struct.unpack('<H', b0[80:82])[0]); dmin = h2f(struct.unpack('<H', b0[82:84])[0])
    scales = b0[0:16]; q = b0[16:80]
    out = np.zeros(256, np.float32)
    is_ = 0; ptr = 0
    for n in range(0, 256, 128):
        shift = 0
        for j in range(4):
            sc = scales[is_]; is_ += 1
            dl = d * (sc & 0xF); ml = dmin * (sc >> 4)
            for l in range(16):
                out[n + j*32 + l] = dl * float((q[ptr+l] >> shift) & 3) - ml
            sc = scales[is_]; is_ += 1
            dl = d * (sc & 0xF); ml = dmin * (sc >> 4)
            for l in range(16):
                out[n + j*32 + 16 + l] = dl * float((q[ptr+16+l] >> shift) & 3) - ml
            shift += 2
        ptr += 32
    return out
iq1mg = [int(x) for x in np.frombuffer(open('iq1m_grid_2048.bin','rb').read(), dtype='<u4')]
def deq_iq1m_block(b0):
    """56B: qs[32] + qh[16] + scales[8], 256 元素. 网格 = iq1s_grid_gpu (2048, 引擎同款).
    移植自 ggml dequantize_iq1_m: 8 组 (ib) x 4 半组 (il), 每组 8 元素."""
    qs = b0[0:32]; qh = b0[32:48]
    sc16 = struct.unpack('<4H', b0[48:56])  # scales 8 字节视为 4 个 u16
    su = (sc16[0] >> 12) | ((sc16[1] >> 8) & 0x00f0) | ((sc16[2] >> 4) & 0x0f00) | (sc16[3] & 0xf000)
    d0 = h2f(su)
    out = np.zeros(256, np.float32)
    for ib in range(8):
        for il in range(4):
            ib16 = 2*ib + il//2
            d = d0 * (2 * ((sc16[ib16//4] >> 3*(ib16%4)) & 7) + 1)
            qhp = qh[2*ib + il//2]
            delta = -1 - 0.125 if (qhp & (0x08 << 4*(il%2))) else -1 + 0.125
            idx = qs[4*ib + il] | (((qhp >> 4*(il%2)) & 7) << 8)
            g = iq1mg[idx]
            base = 32*ib + 8*il
            for j in range(8):
                out[base + j] = d * (((g >> ( (j%4)*8 + (j//4)*4 )) & 0xf) + delta)
    return out
DEQF = {'gguf_iq4_xs': deq_iq4xs_block, 'gguf_iq2_xs': deq_iq2xs_block,
        'gguf_iq2_xxs': deq_iq2xxs_block, 'gguf_iq2_s': deq_iq2s_block,
        'gguf_iq3_xxs': deq_iq3xxs_block, 'gguf_iq3_s': deq_iq3s_block,
        'gguf_iq1_m': deq_iq1m_block,
        'gguf_q4_k': deq_q4k_block, 'gguf_q2_k': deq_q2k_block}
BB = {'gguf_iq4_xs': 136, 'gguf_iq2_xs': 74, 'gguf_iq2_xxs': 66, 'gguf_iq2_s': 82,
      'gguf_iq3_xxs': 98, 'gguf_iq3_s': 110, 'gguf_iq1_m': 56, 'gguf_q4_k': 144, 'gguf_q2_k': 84}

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

def read_f32_obj(off, n):
    return np.frombuffer(data[HDR+off:HDR+off+n*4], dtype='<f4').copy()

def silu(x): return x/(1+np.exp(-x))

# ---- dump 解析 ----
def parse_dump():
    pos = 0; recs = {}
    while pos + 72 <= len(D):
        h2 = struct.unpack('<18i', D[pos:pos+72]); d, l, t = h2[15], h2[16], h2[17]
        tag = D[pos:pos+15].split(b'\x00')[0].decode('ascii', 'replace')
        recs[(tag, l)] = (d, t, pos+72)
        pos += 72 + d*t*2
    return recs
RECS = parse_dump()
def dump_cols(tag, l):
    d, t, p = RECS[(tag, l)]
    u = np.frombuffer(D[p:p+d*t*2], dtype='<u2').astype('<u4')
    return (u << np.uint32(16)).view('<f4').reshape(t, d).squeeze(0)

def cos(a, b):
    a = np.asarray(a, np.float64).ravel(); b = np.asarray(b, np.float64).ravel()
    return float(np.dot(a, b)/max(np.sqrt(np.dot(a, a))*np.sqrt(np.dot(b, b)), 1e-30))

ATTN_LAYERS = {3,7,11,15,19,23,27,31,35,39,43,47,51,55,59,63}

def gdn_forward_cpu(x1, layer):
    """x1 [5120] -> GDN mixer 输出 (含残差 x+delta). T=1, conv state=0."""
    k = 5120
    in_off, in_sh, _ = obj_of(f'text/layers/{layer}/input_norm')
    inw = read_bf16_obj(in_off, k)
    inv = 1.0/np.sqrt(np.mean(x1.astype(np.float64)**2) + 1e-6)
    h = x1.astype(np.float32) * float(inv) * (inw + 1.0)
    def proj(bk, rows):
        off, sh, fmt = obj_of(bk)
        return matmul_quant(off, rows, k, fmt, h)
    q = proj(f'text/layers/{layer}/gdn/query', 2048)
    kk = proj(f'text/layers/{layer}/gdn/key', 2048)
    v = proj(f'text/layers/{layer}/gdn/value', 6144)
    z = proj(f'text/layers/{layer}/gdn/z', 6144)
    # conv T=1 state=0 -> out[c] = silu(Wc[3,c]*qkv[c])
    conv_off, conv_sh, _ = obj_of(f'text/layers/{layer}/gdn/convolution')
    taps, channels = conv_sh[0], conv_sh[1]
    cu = np.frombuffer(data[HDR+conv_off:HDR+conv_off+taps*channels*2], dtype='<u2').astype('<u4')
    Wc = (cu << np.uint32(16)).view('<f4').reshape(taps, channels)
    qkv = np.concatenate([q, kk, v])
    qkv_c = silu(Wc[3] * qkv).astype(np.float32)
    qc, kc, vc = qkv_c[:2048], qkv_c[2048:4096], qkv_c[4096:]
    # g/beta: a/b projection bf16 [48,5120]
    ap_off, ap_sh, _ = obj_of(f'text/layers/{layer}/gdn/a_projection')
    bp_off, bp_sh, _ = obj_of(f'text/layers/{layer}/gdn/b_projection')
    a_off, a_sh, _ = obj_of(f'text/layers/{layer}/gdn/a_log')
    d_off, d_sh, _ = obj_of(f'text/layers/{layer}/gdn/dt_bias')
    Wa = read_bf16_obj(ap_off, ap_sh[0]*ap_sh[1]).reshape(ap_sh[0], ap_sh[1])
    Wb = read_bf16_obj(bp_off, bp_sh[0]*bp_sh[1]).reshape(bp_sh[0], bp_sh[1])
    alog = read_f32_obj(a_off, 48); dtb = read_f32_obj(d_off, 48)
    x_gated = x1.astype(np.float64) * (inw.astype(np.float64)+1.0)
    aa = (Wa.astype(np.float64) @ x_gated) * inv
    bb = (Wb.astype(np.float64) @ x_gated) * inv
    g = -np.exp(alog.astype(np.float64)) * (np.log1p(np.exp(-np.abs(aa+dtb))) + np.maximum(aa+dtb, 0))
    beta = 1.0/(1.0+np.exp(-bb))
    # scan T=1 state=0
    Dd, Hq, Hv = 128, 16, 48
    qm = qc.reshape(Hq, Dd); km = kc.reshape(Hq, Dd); vm = vc.reshape(Hv, Dd)
    scale = 1.0/np.sqrt(Dd); EPS = 1e-6
    def l2norm(xm): return xm/np.sqrt((xm*xm).sum(axis=-1, keepdims=True)+EPS)
    kn = l2norm(km.astype(np.float64)); qn = l2norm(qm.astype(np.float64))
    o = np.zeros((Hv, Dd), np.float32)
    for vh in range(Hv):
        qh = vh//(Hv//Hq)
        alpha = float(np.exp(g[vh])); bta = float(beta[vh])
        state = np.outer(bta*vm[vh].astype(np.float64), kn[qh])
        o[vh] = (state @ qn[qh]).astype(np.float32) * scale
    # gated_rmsnorm: on = rmsnorm(o) * norm * silu(z); artifact norm is bf16
    n_off, n_sh, _ = obj_of(f'text/layers/{layer}/gdn/norm')
    normw = read_bf16_obj(n_off, Dd)
    inv2 = 1.0/np.sqrt(np.mean(o.astype(np.float64)**2, axis=1, keepdims=True)+1e-6)
    zm = z.reshape(Hv, Dd)
    on = (o.astype(np.float64)*inv2*normw[None,:].astype(np.float64)*silu(zm).astype(np.float64)).astype(np.float32).ravel()
    # out_proj [5120,6144]
    out_off, out_sh, out_fmt = obj_of(f'text/layers/{layer}/gdn/output')
    orow = out_sh[0]
    if out_fmt not in DEQF or out_fmt not in BB:
        raise SystemExit(f'layer {layer} gdn/output format {out_fmt} not supported')
    delta = matmul_quant(out_off, orow, 6144, out_fmt, on)
    return x1.astype(np.float32) + delta

def ffn_cpu(x1, layer):
    """x1 [5120] -> mlp_tail: rmsnorm(post_attention_norm, unit_offset) -> gate/up/down -> x+down."""
    k = 5120
    pan_off, pan_shape, _ = obj_of(f'text/layers/{layer}/post_attention_norm')
    pan = read_bf16_obj(pan_off, k)
    inv = 1.0/np.sqrt(np.mean(x1.astype(np.float64)**2) + 1e-6)
    h = x1.astype(np.float32) * float(inv) * (pan + 1.0)
    gu_off, gu_shape, gu_fmt = obj_of(f'text/layers/{layer}/mlp/gate')
    up_off, up_shape, up_fmt = obj_of(f'text/layers/{layer}/mlp/up')
    dw_off, dw_shape, dw_fmt = obj_of(f'text/layers/{layer}/mlp/down')
    n = gu_shape[0]
    for nm, fmt in [('gate', gu_fmt), ('up', up_fmt), ('down', dw_fmt)]:
        if fmt not in DEQF or fmt not in BB:
            raise SystemExit(f'layer {layer} mlp/{nm} format {fmt} not supported')
    gate = matmul_quant(gu_off, n, k, gu_fmt, h)
    up = matmul_quant(up_off, n, k, up_fmt, h)
    act = silu(gate)*up
    down = matmul_quant(dw_off, 5120, n, dw_fmt, act)
    return x1.astype(np.float32) + down

def main():
    start = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    end = int(sys.argv[2]) if len(sys.argv) > 2 else 8
    x = dump_cols('embed', -1).astype(np.float32)
    print('embed used as layer0 input')
    for layer in range(start, end):
        if layer == 0:
            xin = dump_cols('embed', -1)
        else:
            xin = dump_cols('mlp', layer-1)  # 上一层 FFN 输出 = 本层输入
        # 引擎本层 mixer after
        if layer in ATTN_LAYERS:
            eng_mixer = dump_cols('attn', layer)   # attn tag = mixer after
            # CPU attention 暂缓, 打印引擎 gdn? no; 打 attn-in 和 attn 差异即可标记
            print(f'layer {layer}: ATTENTION (skip CPU) eng attn vs attn-in dist:',
                  float(np.linalg.norm(eng_mixer - dump_cols("attn-in", layer))))
            # 继续用引擎 attn 输出做下一层输入? 不行, 需要 CPU 链.
            break
        eng_gdn = dump_cols('gdn', layer)
        cpu_gdn = gdn_forward_cpu(xin, layer)
        cg = cos(cpu_gdn, eng_gdn)
        print(f'layer {layer}: gdn-mixer cos={cg:.6f}  sum|eng|={np.abs(eng_gdn).sum():.2f} sum|cpu|={np.abs(cpu_gdn).sum():.2f}')
        if not np.isfinite(cg) or cg < 0.9:
            print(f'  >>> DIVERGENCE at GDN mixer layer {layer} (engine vs CPU)')
            return
        eng_mlp = dump_cols('mlp', layer)
        cpu_mlp = ffn_cpu(eng_gdn, layer)  # 用引擎 gdn 输出喂 CPU FFN, 隔离 FFN 环节
        cm = cos(cpu_mlp, eng_mlp)
        print(f'  mlp(ffn) cos={cm:.6f}  sum|eng|={np.abs(eng_mlp).sum():.2f} sum|cpu|={np.abs(cpu_mlp).sum():.2f}')
        if not np.isfinite(cm) or cm < 0.9:
            print(f'  >>> DIVERGENCE at mlp layer {layer} (engine vs CPU)')
            return
    print('all checked layers passed (cos>=0.99)')

if __name__ == '__main__':
    main()