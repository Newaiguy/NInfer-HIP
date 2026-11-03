# CPU decode 前向（正确 scan 数学: o = S_new@qn, state 先更新后输出）逐层对比引擎 decode 段.
# 输入: 引擎 decode 段的 gdn-in(layer0) = embed(148636); state: layer0 用 dump, 后续 CPU 自维护.
# 用法: python decode_forward.py [start_layer] [end_layer]
import numpy as np, struct

exec(open('layer_bisect.py').read().split('if __name__')[0])

ATTN_LAYERS = {3,7,11,15,19,23,27,31,35,39,43,47,51,55,59,63}

def load_bf(name):
    u = np.fromfile(name, dtype='<u2').astype('<u4')
    return (u << np.uint32(16)).view('<f4').ravel()

D = open('layers_fix.bin', 'rb').read()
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

# 每层 decode 的输入 (引擎 gdn-in[1] = mixer 输入含 state 影响) 作为"真值输入"
def decode_layer_input(layer):
    return get_all('gdn-in', layer)[1].astype(np.float32)  # decode 段

def gdn_decode_cpu(x1, layer, state_in):
    """decode GDN mixer: 输入 x1 + 该层 state_in[48,128,128] (fp32) -> mixer 输出 + 新 state.
    官方 DeltaNet: o = S_new@qn; S_new = alpha*S_old + beta*(v - alpha*S_old@k)⊗k_norm"""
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
    # conv: T=1, 用 prefill 的 state? 对 layer0 用真实 dump; 后续层 state 未知.
    # 简化: 对 layer>0 我们无法知道 prefill 的 conv state. 用 0 (会引入误差, 但 scan/state 正确性才是重点)
    conv_off, conv_sh, _ = obj_of(f'text/layers/{layer}/gdn/convolution')
    cu = np.frombuffer(data[HDR+conv_off:HDR+conv_off+4*10240*2], dtype='<u2').astype('<u4')
    W = (cu << np.uint32(16)).view('<f4').reshape(4, 10240)
    qkv = np.concatenate([q, kk, v])
    if layer == 0:
        qkv_pre = np.fromfile('gdn_qkv.bin', dtype='<u2').astype('<u4')
        qkv_pre = (qkv_pre << np.uint32(16)).view('<f4')
        qkv_c = silu(W[2]*qkv_pre + W[3]*qkv).astype(np.float32)
    else:
        qkv_c = silu(W[3]*qkv).astype(np.float32)  # conv state 未知, 近似
    qc, kc, vc = qkv_c[:2048], qkv_c[2048:4096], qkv_c[4096:]
    # g/beta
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
    # scan
    Dd, Hq, Hv = 128, 16, 48
    qm = qc.reshape(Hq, Dd).astype(np.float64); km = kc.reshape(Hq, Dd).astype(np.float64)
    vm = vc.reshape(Hv, Dd).astype(np.float64)
    def l2norm(xm): return xm/np.sqrt((xm*xm).sum(axis=-1, keepdims=True)+1e-6)
    kn = l2norm(km); qn = l2norm(qm)
    scale = 1.0/np.sqrt(Dd)
    o = np.zeros((Hv, Dd), np.float32)
    state_new = np.zeros_like(state_in)
    for vh in range(Hv):
        qh = vh//3
        st = state_in[vh].astype(np.float64)
        alpha = float(np.exp(g[vh])); bta = float(beta[vh])
        partial = st @ kn[qh]
        delta = bta*(vm[vh] - alpha*partial)
        st_new = alpha*st + np.outer(delta, kn[qh])
        o[vh] = (st_new @ qn[qh]).astype(np.float32) * scale
        state_new[vh] = st_new
    # on
    n_off, _, _ = obj_of(f'text/layers/{layer}/gdn/norm')
    normw = read_bf16_obj(n_off, Dd)
    inv2 = 1.0/np.sqrt(np.mean(o.astype(np.float64)**2, axis=1, keepdims=True)+1e-6)
    zm = z.reshape(Hv, Dd)
    on = (o.astype(np.float64)*inv2*normw[None,:].astype(np.float64)*silu(zm).astype(np.float64)).astype(np.float32).ravel()
    out_off, out_sh, out_fmt = obj_of(f'text/layers/{layer}/gdn/output')
    delta = matmul_quant(out_off, out_sh[0], 6144, out_fmt, on)
    return x1.astype(np.float32) + delta, state_new

def ffn_cpu(x1, layer):
    k = 5120
    pan_off, pan_shape, _ = obj_of(f'text/layers/{layer}/post_attention_norm')
    pan = read_bf16_obj(pan_off, k)
    inv = 1.0/np.sqrt(np.mean(x1.astype(np.float64)**2) + 1e-6)
    h = x1.astype(np.float32) * float(inv) * (pan + 1.0)
    gu_off, gu_shape, gu_fmt = obj_of(f'text/layers/{layer}/mlp/gate')
    up_off, up_shape, up_fmt = obj_of(f'text/layers/{layer}/mlp/up')
    dw_off, dw_shape, dw_fmt = obj_of(f'text/layers/{layer}/mlp/down')
    n = gu_shape[0]
    gate = matmul_quant(gu_off, n, k, gu_fmt, h)
    up = matmul_quant(up_off, n, k, up_fmt, h)
    act = silu(gate)*up
    down = matmul_quant(dw_off, 5120, n, dw_fmt, act)
    return x1.astype(np.float32) + down

def main():
    start = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    end = int(sys.argv[2]) if len(sys.argv) > 2 else 8
    state_in = np.fromfile('gdn_state_in_verify.bin', dtype='<f4').reshape(48,128,128)
    print('decode per-layer isolation (engine decode inputs -> CPU mixer/FFN)')
    for layer in range(start, end):
        xin = decode_layer_input(layer)   # 引擎的 mixer 输入 (含 state 影响)
        if layer in ATTN_LAYERS:
            print(f'layer {layer}: ATTENTION (skip CPU)')
            continue
        cpu_out, _ = gdn_decode_cpu(xin, layer, state_in)
        eng = get_all('gdn', layer)[1]
        c = cos(cpu_out, eng)
        print(f'layer {layer}: gdn-dec cos={c:.5f}')
        if not np.isfinite(c) or c < 0.9:
            print(f'  >>> DIVERGENCE at decoder GDN layer {layer}')
            return
        # FFN 隔离: 用引擎 mixer 输出喂 CPU FFN
        eng_mixer = eng.astype(np.float32)
        cpu_mlp = ffn_cpu(eng_mixer, layer)
        eng_mlp = get_all('mlp', layer)[1]
        cm = cos(cpu_mlp, eng_mlp)
        print(f'  mlp-dec cos={cm:.5f}')
        if not np.isfinite(cm) or cm < 0.9:
            print(f'  >>> DIVERGENCE at mlp layer {layer}')
            return
    print('checked decode layers passed')

if __name__ == '__main__':
    import sys
    main()