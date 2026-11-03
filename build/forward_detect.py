# CPU 逐层前向（自洽，不依赖引擎 dump 隔离），对比每层引擎 dump，二分找第一个分叉层.
# 每层只用最后一列 t=6（最快），对比 dump 第 6 列。
# GDN: norm_control -> qkv(IQ4_XS) -> conv -> recurrent -> rmsnorm(silu(z)) -> out_proj(IQ4_XS)
# FFN: rmsnorm -> gate/up(IQ2) -> silu*up -> down(IQ2_S)
# attn: 略（先跳过，聚焦 GDN 链）
import struct, numpy as np, json

ART = r'E:\ninfer-models\qwen3_8_27b_gsq_iq3s.ninfer'
HDR = 249856
data = open(ART, 'rb').read()
DUMP = 'layers_dump.bin'
D = open(DUMP, 'rb').read()

with open(ART, 'rb') as f:
    hd = f.read(32); jb = struct.unpack('<Q', hd[8:16])[0]; f.seek(32)
    hdr = json.loads(f.read(jb))
binds = hdr['bindings']
objmap = {o['id']: o for o in hdr['objects']}
def obj_of(bk):
    o = objmap[binds[bk]['object']]
    return o['offset'], o['shape'], o['format']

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

def deq_iq4xs_block(b0):
    d = h2f(struct.unpack('<H', b0[0:2])[0]); sh = struct.unpack('<H', b0[2:4])[0]; sc_l = b0[4:8]
    out = np.zeros(256, np.float32)
    for u in range(8):
        ls = (sc_l[u//2] >> (4*(u & 1)) & 0xF) | (((sh >> (2*u)) & 3) << 4)
        s = d * float(ls - 32)
        lo0, lo1 = struct.unpack('<II', b0[8+16*u:16+16*u])
        hi0, hi1 = struct.unpack('<II', b0[16+16*u:24+16*u])
        for j, qj in enumerate([lo0, lo1, hi0, hi1]):
            for k in range(8):
                out[u*32 + j*8 + k] = float(TABLE4[(qj >> (4*k)) & 0xF]) * s
    return out
TABLE4 = np.array([-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113], dtype=np.int8)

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
        out[base:(base+32)] = vals*f0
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

def parse_dump():
    pos = 0; recs = {}
    while pos + 72 <= len(D):
        h2 = struct.unpack('<18i', D[pos:pos+72]); d, l, t = h2[15], h2[16], h2[17]
        tag = D[pos:pos+15].split(b'\x00')[0].decode('ascii', 'replace')
        recs[(tag, l, t)] = (d, pos+72)
        pos += 72 + d*t*2
    return recs
RECS = parse_dump()

def dump_cols(tag, l, t):
    d, p = RECS[(tag, l, t)]
    u = np.frombuffer(D[p:p+d*t*2], dtype='<u2').astype('<u4')
    return (u << np.uint32(16)).view('<f4').reshape(t, d)

def cos(a, b):
    a = np.asarray(a, np.float64).ravel(); b = np.asarray(b, np.float64).ravel()
    return float(np.dot(a, b)/max(np.sqrt(np.dot(a, a))*np.sqrt(np.dot(b, b)), 1e-30))

ATTN_LAYERS = {3,7,11,15,19,23,27,31,35,39,43,47,51,55,59,63}

def ffn_forward(x1, layer):
    """x1 [k=5120] -> FFN 输出"""
    pan_off, pan_shape, _ = obj_of(f'text/layers/{layer}/post_attention_norm')
    k = pan_shape[0]
    pan = read_bf16_obj(pan_off, k)
    inv = 1.0/np.sqrt(np.mean(x1.astype(np.float64)**2) + 1e-6)
    h = (x1.astype(np.float32) * float(inv) * (pan + 1.0))
    # gate/up/down
    gu_off, gu_shape, _ = obj_of(f'text/layers/{layer}/mlp/gate')
    up_off, up_shape, _ = obj_of(f'text/layers/{layer}/mlp/up')
    dw_off, dw_shape, _ = obj_of(f'text/layers/{layer}/mlp/down')
    n = gu_shape[0]
    gate = matmul_quant(gu_off, n, k, 74, deq_iq2xs_block, h)
    up = matmul_quant(up_off, n, k, 66, deq_iq2xxs_block, h)
    act = gate/(1+np.exp(-gate))*up
    down = matmul_quant(dw_off, 5120, n, 82, deq_iq2s_block, act)
    return x1.astype(np.float32) + down

def gdn_forward(x1, layer):
    """x1 [5120] -> GDN 输出 (含残差)"""
    k = 5120
    # norm_control: h = rmsnorm(x) * (input_norm + 1)  (unit_offset=true)
    in_off, in_sh, _ = obj_of(f'text/layers/{layer}/input_norm')
    inw = read_bf16_obj(in_off, k)
    inv = 1.0/np.sqrt(np.mean(x1.astype(np.float64)**2) + 1e-6)
    h = x1.astype(np.float32) * float(inv) * (inw + 1.0)
    # qkv: [10240,5120] IQ4_XS (query/key/value/z 是共享切片? 从 converter: gdn query/key/value/z 各自权重)
    # 简化: qkv 用 gdn/qkv? 实际 artifact: gdn/query, key, value, z 分开.
    q_off, q_sh, q_fmt = obj_of(f'text/layers/{layer}/gdn/query')
    kk_off, kk_sh, _ = obj_of(f'text/layers/{layer}/gdn/key')
    v_off, v_sh, _ = obj_of(f'text/layers/{layer}/gdn/value')
    z_off, z_sh, _ = obj_of(f'text/layers/{layer}/gdn/z')
    qrows, kkrows, vrows, zrows = q_sh[0], kk_sh[0], v_sh[0], z_sh[0]
    bq = 136  # IQ4_XS
    q = matmul_quant(q_off, qrows, k, 136, deq_iq4xs_block, h)
    kk = matmul_quant(kk_off, kkrows, k, 136, deq_iq4xs_block, h)
    v = matmul_quant(v_off, vrows, k, 136, deq_iq4xs_block, h)
    z = matmul_quant(z_off, zrows, k, 136, deq_iq4xs_block, h)
    qkv = np.concatenate([q, kk, v])
    # conv
    conv_off, conv_sh, _ = obj_of(f'text/layers/{layer}/gdn/convolution')
    taps, channels = conv_sh[0], conv_sh[1]
    cu = np.frombuffer(data[HDR+conv_off:HDR+conv_off+taps*channels*2], dtype='<u2').astype('<u4')
    Wc = (cu << np.uint32(16)).view('<f4').reshape(taps, channels)
    # T=7 prefill, conv_state 全零 -> out[t]=silu(sum_r Wc[r]*qkv[t-r])
    # 简化只算最后一列 t=6: 需要 qkv[t-r] 前 4 列! 所以 conv 需要全部 T.
    # 这里只做单列(自洽前向需要全 T) —— 单独处理. 先返回占位.
    return None  # GDN 需要全 T, 单独实现

print('GDN 需要全 T 序列, conv/recurrent 无法单列. 改在下一个脚本实现完整前向.')