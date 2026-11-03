# CPU decode 逐层 GDN mixer delta 验证（不被残差掩盖）。
# 每个 layer 用"引擎该层真实 state_in dump" + "引擎该层 gdn-in[decode] 输入" -> CPU mixer delta,
# 与引擎 (gdn[decode] - gdn-in[decode]) 对比. 直接对 delta, GDN 小信号也无所遁形.
# 同 run: layer_all4.bin (prefill+decode 段, T=1) + gdn_state_in_{gidx}.bin (decode 读到的 state).
import numpy as np, struct, sys

exec(open('layer_bisect.py').read().split('if __name__')[0])

def load_bf(name):
    u = np.fromfile(name, dtype='<u2').astype('<u4')
    return (u << np.uint32(16)).view('<f4').ravel()

D = open('layer_all4.bin', 'rb').read()
def get_all(tag, l):
    pos = 0; out = []
    while pos+72 <= len(D):
        h2 = struct.unpack('<18i', D[pos:pos+72]); d, ll, tt = h2[15], h2[16], h2[17]
        t = D[pos:pos+15].split(b'\0')[0].decode('ascii', 'replace')
        if t == tag and ll == l:
            u = np.frombuffer(D[pos+72:pos+72+d*tt*2], dtype='<u2').astype('<u4')
            out.append((u << np.uint32(16)).view('<f4').reshape(tt, d).squeeze(0))
        pos += 72 + d*tt*2
    return out

def gdn_decode_delta(x1, layer, state_in, conv_state_in):
    """decode GDN mixer: 输入 x1 + recurrent state_in + conv_state_in -> mixer delta"""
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
    conv_off, conv_sh, _ = obj_of(f'text/layers/{layer}/gdn/convolution')
    cu = np.frombuffer(data[HDR+conv_off:HDR+conv_off+4*10240*2], dtype='<u2').astype('<u4')
    W = (cu << np.uint32(16)).view('<f4').reshape(4, 10240)
    qkv = np.concatenate([q, kk, v])
    # conv: T=1 decode, out = silu(w0*s0 + w1*s1 + w2*s2 + w3*qkv_current)
    # conv_state_in dumped as BF16 u16 [10240*3] (channel-major); row 0 = oldest history.
    csu = conv_state_in.astype(np.uint32).reshape(3, 10240)
    cs = (csu << np.uint32(16)).view('<f4')
    acc = np.zeros(10240, np.float64)
    for s in range(3):
        acc += W[s].astype(np.float64) * cs[s, :].astype(np.float64)
    acc += W[3].astype(np.float64) * qkv.astype(np.float64)
    qkv_c = silu(acc.astype(np.float32)).astype(np.float32)
    qc, kc, vc = qkv_c[:2048], qkv_c[2048:4096], qkv_c[4096:]
    ap_off, ap_sh, _ = obj_of(f'text/layers/{layer}/gdn/a_projection')
    bp_off, bp_sh, _ = obj_of(f'text/layers/{layer}/gdn/b_projection')
    a_off, _, _ = obj_of(f'text/layers/{layer}/gdn/a_log')
    d_off, _, _ = obj_of(f'text/layers/{layer}/gdn/dt_bias')
    Wa = read_bf16_obj(ap_off, ap_sh[0]*ap_sh[1]).reshape(ap_sh[0], ap_sh[1])
    Wb = read_bf16_obj(bp_off, bp_sh[0]*bp_sh[1]).reshape(bp_sh[0], bp_sh[1])
    alog = read_f32_obj(a_off, 48); dtb = read_f32_obj(d_off, 48)
    xg = x1.astype(np.float64) * (inw.astype(np.float64)+1.0)
    aa = (Wa.astype(np.float64) @ xg) * inv
    bb = (Wb.astype(np.float64) @ xg) * inv
    softplus = lambda xm: np.log1p(np.exp(-np.abs(xm))) + np.maximum(xm, 0)
    g = -np.exp(alog.astype(np.float64)) * softplus(aa + dtb)
    beta = 1.0/(1.0+np.exp(-bb))
    Dd, Hq, Hv = 128, 16, 48
    qm = qc.reshape(Hq, Dd).astype(np.float64); km = kc.reshape(Hq, Dd).astype(np.float64)
    vm = vc.reshape(Hv, Dd).astype(np.float64)
    def l2norm(xm): return xm/np.sqrt((xm*xm).sum(axis=-1, keepdims=True)+1e-6)
    kn = l2norm(km); qn = l2norm(qm)
    scale = 1.0/np.sqrt(Dd)
    o = np.zeros((Hv, Dd), np.float32)
    for vh in range(Hv):
        qh = vh//3
        st = state_in[vh].astype(np.float64)
        alpha = float(np.exp(g[vh])); bta = float(beta[vh])
        partial = st @ kn[qh]
        delta = bta*(vm[vh] - alpha*partial)
        st_new = alpha*st + np.outer(delta, kn[qh])
        o[vh] = (st_new @ qn[qh]).astype(np.float32) * scale
    n_off, _, _ = obj_of(f'text/layers/{layer}/gdn/norm')
    normw = read_bf16_obj(n_off, Dd)
    inv2 = 1.0/np.sqrt(np.mean(o.astype(np.float64)**2, axis=1, keepdims=True)+1e-6)
    zm = z.reshape(Hv, Dd)
    on = (o.astype(np.float64)*inv2*normw[None,:].astype(np.float64)*silu(zm).astype(np.float64)).astype(np.float32).ravel()
    out_off, out_sh, out_fmt = obj_of(f'text/layers/{layer}/gdn/output')
    return matmul_quant(out_off, out_sh[0], 6144, out_fmt, on)

def main():
    start = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    end = int(sys.argv[2]) if len(sys.argv) > 2 else 64
    real_layers = [l for l in range(end) if l not in {3,7,11,15,19,23,27,31,35,39,43,47,51,55,59,63}]
    for layer in real_layers:
        if layer < start: continue
        gidx = sum(1 for x in range(layer) if x not in {3,7,11,15,19,23,27,31,35,39,43,47,51,55,59,63})
        xin_all = get_all('gdn-in', layer)
        if len(xin_all) < 2:
            print(f'layer {layer}: no decode record'); continue
        xin = xin_all[1].astype(np.float32)   # decode 段输入
        state_in = np.fromfile(f'gdn_state_in_{gidx}.bin', dtype='<f4').reshape(48,128,128)
        conv_state_in = np.fromfile(f'conv_state_in_{gidx}.bin', dtype='<u2')
        cpu_delta = gdn_decode_delta(xin, layer, state_in, conv_state_in)
        eng_out = get_all('gdn', layer)[1].astype(np.float32)
        eng_delta = eng_out - xin
        c = cos(cpu_delta, eng_delta)
        n_cpu, n_eng = np.linalg.norm(cpu_delta), np.linalg.norm(eng_delta)
        print(f'layer {layer:2d} (gidx {gidx:2d}): delta cos={c:.5f} |cpu|={n_cpu:.4f} |eng|={n_eng:.4f}')
        if not np.isfinite(c) or c < 0.90:
            print(f'  >>> DIVERGENCE at decode GDN layer {layer} (delta cos={c})')
            return
    print('all decode GDN deltas match')

if __name__ == '__main__':
    main()