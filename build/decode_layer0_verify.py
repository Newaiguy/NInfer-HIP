# decode 阶段 layer0-3 CPU 参考 vs 引擎 (layers_fix.bin 的 decode 段 = 每个 tag 第 2 次出现)
# 输入: decode 的 gdn-in(layer0) + prefill 写入的 layer0 recurrent state (gdn_state_in_verify.bin fp32)
import struct, numpy as np, json

exec(open('layer_bisect.py').read().split('if __name__')[0])

D = open('layers_fix.bin','rb').read()
def get_all(tag, l):
    pos = 0; out = []
    while pos+72 <= len(D):
        h2 = struct.unpack('<18i', D[pos:pos+72]); d, ll, tt = h2[15], h2[16], h2[17]
        t2 = D[pos:pos+15].split(b'\0')[0].decode('ascii','replace')
        if t2 == tag and ll == l:
            u = np.frombuffer(D[pos+72:pos+72+d*tt*2], dtype='<u2').astype('<u4')
            out.append((u << np.uint32(16)).view('<f4').reshape(tt, d).squeeze(0))
        pos += 72 + d*tt*2
    return out

def gdn_decode_cpu(x1, layer, state_in):
    """decode GDN: x1[5120] + prefill state_in[48,128,128] (fp32) -> mixer 输出"""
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
    # conv T=1: state 是 prefill 的 conv state (3 个 tap), 需要 layer0 conv state!
    # 简化: T=1 decode conv 用 conv_state 的前 3 taps
    conv_off, conv_sh, _ = obj_of(f'text/layers/{layer}/gdn/convolution')
    taps, channels = conv_sh[0], conv_sh[1]
    cu = np.frombuffer(data[HDR+conv_off:HDR+conv_off+taps*channels*2], dtype='<u2').astype('<u4')
    Wc = (cu << np.uint32(16)).view('<f4').reshape(taps, channels)
    qkv = np.concatenate([q, kk, v])
    # decode conv: y = W[0]*s0 + W[1]*s1 + W[2]*s2 + W[3]*x
    # prefill T=1 后 conv_state_out = [0, 0, x_prefill] (已验证 tap2 == gdn_qkv.bin)
    qkv_pre = np.fromfile('gdn_qkv.bin', dtype='<u2').astype('<u4')
    qkv_pre = (qkv_pre << np.uint32(16)).view('<f4')
    qkv_c = silu(Wc[2]*qkv_pre + Wc[3]*qkv).astype(np.float32)
    qc, kc, vc = qkv_c[:2048], qkv_c[2048:4096], qkv_c[4096:]
    # g/beta
    ap_off, ap_sh, _ = obj_of(f'text/layers/{layer}/gdn/a_projection')
    bp_off, bp_sh, _ = obj_of(f'text/layers/{layer}/gdn/b_projection')
    a_off, a_sh, _ = obj_of(f'text/layers/{layer}/gdn/a_log')
    d_off, d_sh, _ = obj_of(f'text/layers/{layer}/gdn/dt_bias')
    Wa = read_bf16_obj(ap_off, ap_sh[0]*ap_sh[1]).reshape(ap_sh[0], ap_sh[1])
    Wb = read_bf16_obj(bp_off, bp_sh[0]*bp_sh[1]).reshape(bp_sh[0], bp_sh[1])
    alog = read_f32_obj(a_off, 48); dtb = read_f32_obj(d_off, 48)
    xg = x1.astype(np.float64) * (inw.astype(np.float64)+1.0)
    aa = (Wa.astype(np.float64) @ xg) * inv
    bb = (Wb.astype(np.float64) @ xg) * inv
    softplus = lambda xm: np.log1p(np.exp(-np.abs(xm))) + np.maximum(xm, 0)
    g = -np.exp(alog.astype(np.float64)) * softplus(aa + dtb)
    beta = 1.0/(1.0+np.exp(-bb))
    # scan with state_in (prefill state): o = state @ qn * scale; 然后 state 更新但输出只需当前
    Dd, Hq, Hv = 128, 16, 48
    qm = qc.reshape(Hq, Dd).astype(np.float64); km = kc.reshape(Hq, Dd).astype(np.float64)
    vm = vc.reshape(Hv, Dd).astype(np.float64)
    scale = 1.0/np.sqrt(Dd); EPS = 1e-6
    def l2norm(xm): return xm/np.sqrt((xm*xm).sum(axis=-1, keepdims=True)+EPS)
    kn = l2norm(km); qn = l2norm(qm)
    o = np.zeros((Hv, Dd), np.float32)
    for vh in range(Hv):
        qh = vh//(Hv//Hq)
        alpha = float(np.exp(g[vh])); bta = float(beta[vh])
        st = state_in[vh].astype(np.float64)
        # o = state @ qn * scale
        o[vh] = (st @ qn[qh]).astype(np.float32) * scale
    # gated rmsnorm + out_proj
    n_off, n_sh, _ = obj_of(f'text/layers/{layer}/gdn/norm')
    normw = read_bf16_obj(n_off, Dd)
    inv2 = 1.0/np.sqrt(np.mean(o.astype(np.float64)**2, axis=1, keepdims=True)+1e-6)
    zm = z.reshape(Hv, Dd)
    on = (o.astype(np.float64)*inv2*normw[None,:].astype(np.float64)*silu(zm).astype(np.float64)).astype(np.float32).ravel()
    out_off, out_sh, out_fmt = obj_of(f'text/layers/{layer}/gdn/output')
    delta = matmul_quant(out_off, out_sh[0], 6144, out_fmt, on)
    return x1.astype(np.float32) + delta

# decode 输入 = decode 段 gdn-in layer0
xin_dec = get_all('gdn-in', 0)[1].astype(np.float32)
state_in = np.fromfile('gdn_state_in_verify.bin', dtype='<f4').reshape(48, 128, 128)
print('decode input range', xin_dec.min(), xin_dec.max())
# 用 CPU 算 layer0 decode GDN (近似 conv state=0)
cpu_out = gdn_decode_cpu(xin_dec, 0, state_in)
eng_out = get_all('gdn', 0)[1]
c = cos(cpu_out, eng_out)
print('layer0 decode GDN cos(CPU, engine) =', c)
print('eng out sum', eng_out.sum(), 'cpu out sum', cpu_out.sum())
print('eng[0:8]:', eng_out[:8])
print('cpu[0:8]:', cpu_out[:8])
