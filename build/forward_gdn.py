# CPU 完整 GDN 前向（复用已验证 layer0 数学，全 T=7），对比引擎 dump.
# 用于二分定位第一个分叉层。用法: python forward_gdn.py <layer>
import struct, numpy as np, json, sys

ART = r'E:\ninfer-models\qwen3_8_27b_gsq_iq3s.ninfer'
HDR = 249856
data = open(ART, 'rb').read()

with open(ART, 'rb') as f:
    hd = f.read(32); jb = struct.unpack('<Q', hd[8:16])[0]; f.seek(32)
    hdr = json.loads(f.read(jb))
binds = hdr['bindings']
objmap = {o['id']: o for o in hdr['objects']}
def obj_of(bk):
    """返回 (量化字节offset, shape[行数], format). 支持共享切片的 parts (元素range→行偏移)."""
    v = binds[bk]
    if 'parts' in v:
        p = v['parts'][0]
        o = objmap[p['object']]
        shape = o['shape']; fmt = o['format']
        row_elems = shape[1]  # 每行元素数
        start_row = p['range'][0] // row_elems
        nrows = (p['range'][1] - p['range'][0]) // row_elems
        blockbytes = {'gguf_iq4_xs': 136, 'gguf_iq2_xs': 74, 'gguf_iq2_xxs': 66,
                      'gguf_iq2_s': 82, 'gguf_iq3_s': 110, 'gguf_iq4_nl': 144,
                      'gguf_q4_k': 144, 'gguf_q8_0': 34}.get(fmt, 0)
        rowbytes = (row_elems // 256) * blockbytes
        return o['offset'] + start_row * rowbytes, (nrows, row_elems), fmt
    o = objmap[v['object']]
    return o['offset'], o['shape'], o['format']

def h2f(u): return struct.unpack('<e', struct.pack('<H', u))[0]
TABLE4 = np.array([-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113], dtype=np.int8)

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

def matmul_quant(off, rows, k, blockbytes, hcol):
    out = np.zeros(rows, np.float32); nblk = k // 256
    for r in range(rows):
        rowoff = off + r*nblk*blockbytes; acc = 0.0
        for bb in range(nblk):
            b0 = data[HDR+rowoff+bb*blockbytes : HDR+rowoff+(bb+1)*blockbytes]
            acc += np.dot(deq_iq4xs_block(b0), hcol[bb*256:(bb+1)*256])
        out[r] = acc
    return out

def read_bf16_obj(off, n):
    u = np.frombuffer(data[HDR+off:HDR+off+n*2], dtype='<u2').astype('<u4')
    return (u << np.uint32(16)).view('<f4').copy()

def silu(x): return x/(1+np.exp(-x))

def gdn_forward_full(x, layer):
    """x [T=7, 5120] bf16 值 → GDN 输出 [T,5120] 含残差. 全 T 序列."""
    T = x.shape[0]; k = 5120
    xn = x.astype(np.float64)
    # norm_control: h = rmsnorm(x)·(input_norm+1); g/beta = gate proj
    in_off, in_sh, _ = obj_of(f'text/layers/{layer}/input_norm')
    inw = read_bf16_obj(in_off, k)
    inv = 1.0/np.sqrt(np.mean(xn*xn, axis=1, keepdims=True) + 1e-6)
    h = (xn * inv * (inw + 1.0)).astype(np.float32)   # [T,k]
    # qkv (IQ4_XS)
    q_off, q_sh, _ = obj_of(f'text/layers/{layer}/gdn/query')
    kk_off, kk_sh, _ = obj_of(f'text/layers/{layer}/gdn/key')
    v_off, v_sh, _ = obj_of(f'text/layers/{layer}/gdn/value')
    z_off, z_sh, _ = obj_of(f'text/layers/{layer}/gdn/z')
    qr, kr_, vr, zr = q_sh[0], kk_sh[0], v_sh[0], z_sh[0]
    q = np.stack([matmul_quant(q_off, qr, k, 136, h[t]) for t in range(T)])
    kk = np.stack([matmul_quant(kk_off, kr_, k, 136, h[t]) for t in range(T)])
    v = np.stack([matmul_quant(v_off, vr, k, 136, h[t]) for t in range(T)])
    z = np.stack([matmul_quant(z_off, zr, k, 136, h[t]) for t in range(T)])
    # conv
    conv_off, conv_sh, _ = obj_of(f'text/layers/{layer}/gdn/convolution')
    taps, channels = conv_sh[0], conv_sh[1]
    cu = np.frombuffer(data[HDR+conv_off:HDR+conv_off+taps*channels*2], dtype='<u2').astype('<u4')
    Wc = (cu << np.uint32(16)).view('<f4').reshape(taps, channels)
    qkv = np.concatenate([q, kk, v], axis=1)  # [T, 10240]
    out_conv = np.zeros((T, channels), np.float32)
    for t in range(T):
        acc = np.zeros(channels, np.float32)
        for r in range(taps):
            pos = t - (taps - 1 - r)  # W[0]·x_{t-3}, W[3]·x_t
            if pos >= 0: acc += Wc[r]*qkv[pos]
        out_conv[t] = silu(acc)
    qc, kc, vc = out_conv[:, :qr], out_conv[:, qr:qr+kr_], out_conv[:, qr+kr_:]
    # recurrent (全 T, state 从 0)
    D, Hq, Hv = 128, 16, 48
    qr2 = qc.reshape(T, Hq, D); kr2 = kc.reshape(T, Hq, D); vr2 = vc.reshape(T, Hv, D)
    # g/beta: aa = dot(a_proj, x·(1+nw)), g = -exp(alog)·softplus(aa·inv+dtb), beta = sigmoid(bb·inv)
    # a/b_projection 是 bf16 [48,5120]
    ap_off, ap_sh, _ = obj_of(f'text/layers/{layer}/gdn/a_projection')
    bp_off, bp_sh, _ = obj_of(f'text/layers/{layer}/gdn/b_projection')
    a_off, a_sh, _ = obj_of(f'text/layers/{layer}/gdn/a_log')
    d_off, d_sh, _ = obj_of(f'text/layers/{layer}/gdn/dt_bias')
    def read_bf16_mat(off, rows, cols):
        u = np.frombuffer(data[HDR+off:HDR+off+rows*cols*2], dtype='<u2').astype('<u4')
        return (u << np.uint32(16)).view('<f4').reshape(rows, cols)
    Wa = read_bf16_mat(ap_off, ap_sh[0], ap_sh[1])
    Wb = read_bf16_mat(bp_off, bp_sh[0], bp_sh[1])
    alog = read_bf16_obj(a_off, 48)
    dtb = read_bf16_obj(d_off, 48)
    def softplus(xm): return np.log1p(np.exp(-np.abs(xm))) + np.maximum(xm, 0)
    def sigmoid(xm): return 1.0/(1.0+np.exp(-xm))
    x_gated = xn * (inw + 1.0)  # [T,k] = x·(1+nw)
    aa = (Wa.astype(np.float64) @ x_gated.T).T * inv  # [T,48] dot·inv
    bb = (Wb.astype(np.float64) @ x_gated.T).T * inv
    g = -np.exp(alog[None, :]) * softplus(aa + dtb[None, :])
    beta = sigmoid(bb)
    # ---- 递归 (照 gdn_recurrent_verify.py) ----
    scale = 1.0/np.sqrt(D); EPS = 1e-6
    def l2norm(xm):
        return xm/np.sqrt((xm*xm).sum(axis=-1, keepdims=True)+EPS)
    state = np.zeros((Hv, D, D), np.float64)
    o = np.zeros((T, Hv, D), np.float32)
    for t in range(T):
        kn = l2norm(kr2[t].astype(np.float64))
        qn = l2norm(qr2[t].astype(np.float64))
        for vh in range(Hv):
            qh = vh//(Hv//Hq)
            alpha = float(np.exp(g[t, vh])); bta = float(beta[t, vh])
            v0 = vr2[t, vh].astype(np.float64)
            for r in range(D):
                partial = float(np.dot(state[vh, r, :], kn[qh]))
                delta = bta*(v0[r] - alpha*partial)
                state[vh, r, :] = alpha*state[vh, r, :] + delta*kn[qh]
            o[t, vh] = (state[vh, :, :] @ qn[qh]).astype(np.float32) * scale
    o = o.reshape(T, Hv*D)
    # gated_rmsnorm: on = rmsnorm(o)·norm·silu(z)
    n_off, n_sh, _ = obj_of(f'text/layers/{layer}/gdn/norm')
    normw = read_bf16_obj(n_off, D)
    inv2 = 1.0/np.sqrt(np.mean(o.astype(np.float64)**2, axis=1, keepdims=True)+1e-6)
    on = (o.astype(np.float64)*inv2*np.tile(normw[None, :], (1, 48))*silu(z)).astype(np.float32)
    # out_proj: [5120,6144] IQ4_XS
    out_off, out_sh, _ = obj_of(f'text/layers/{layer}/gdn/output')
    orow = out_sh[0]
    delta = np.stack([matmul_quant(out_off, orow, 6144, 136, on[t]) for t in range(T)])
    return x.astype(np.float32) + delta

if __name__ == '__main__':
    layer = int(sys.argv[1])
    # 输入: 上一 mlp 输出 (dump)
    D = open('layers_dump.bin','rb').read(); pos=0; recs={}
    while pos+72<=len(D):
        h2 = struct.unpack('<18i', D[pos:pos+72]); d,l,t = h2[15], h2[16], h2[17]
        tag = D[pos:pos+15].split(b'\x00')[0].decode(); recs[(tag,l,t)]=(d,pos+72); pos+=72+d*t*2
    def dump_cols(tag,l,t):
        d,p = recs[(tag,l,t)]
        u = np.frombuffer(D[p:p+d*t*2],dtype='<u2').astype('<u4')
        return (u<<np.uint32(16)).view('<f4').reshape(t,d)
    x_in = dump_cols('embed',-1,7) if layer==0 else dump_cols('mlp',layer-1,7)
    cpu_out = gdn_forward_full(x_in, layer)
    eng_out = dump_cols('gdn',layer,7)
    def cos(a,b):
        a=np.asarray(a,np.float64).ravel(); b=np.asarray(b,np.float64).ravel()
        return float(np.dot(a,b)/max(np.sqrt(np.dot(a,a))*np.sqrt(np.dot(b,b)),1e-30))
    print(f'layer{layer} GDN: cos={cos(cpu_out,eng_out):.6f} |cpu|max={np.abs(cpu_out).max():.4f} |eng|max={np.abs(eng_out).max():.4f} diffmax={np.abs(cpu_out-eng_out).max():.4f}')
    # 也测 FFN
    # (单独)