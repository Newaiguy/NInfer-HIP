# decode 第 1 步逐层对拍（同 run layer_all6 + per-step GDN dumps）。
# 布局: [t][h][d] token-major; layer_all6 每个 tag 记录: [0]=prefill, [1]=decode s1, [2]=s2, [3]=s3
# 方法: 逐 GDN 层验证 CPU gdn_mixer (用引擎 gdn_q/k/v/z/g/beta + state_in) -> 对比引擎 gdn;
#       再喂 CPU ffn -> 对比引擎 mlp. 任何一处 <0.9 即 divergence.
import numpy as np, struct, sys, os

exec(open('layer_bisect.py').read().split('if __name__')[0])

D = open('layer_all6.bin','rb').read()
def get_all(tag, l):
    pos = 0; out = []
    while pos+72 <= len(D):
        h2 = struct.unpack('<18i', D[pos:pos+72]); d, ll, tt = h2[15], h2[16], h2[17]
        t2 = D[pos:pos+15].split(b'\0')[0].decode('ascii','replace')
        if t2 == tag and ll == l:
            u = np.frombuffer(D[pos+72:pos+72+d*tt*2], dtype='<u2').astype('<u4')
            out.append((u << np.uint32(16)).view('<f4').reshape(tt, d))
        pos += 72 + d*tt*2
    return out

def gdn_mixer_cpu(x1, layer, gidx, state, state_s):
    """decode GDN mixer 完整: norm_control -> proj -> conv -> scan(state) -> gated_rmsnorm -> o_proj"""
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
    # conv (decode T=1): 用引擎 dump 的 gdn_q/k/v/z (已 conv+silu), 隔离 conv 环节.
    qc = np.fromfile(f'gdn_q_{gidx}_s{state_s}.bin', dtype='<u2').astype('<u4')
    qc = (qc << np.uint32(16)).view('<f4')
    kc = np.fromfile(f'gdn_k_{gidx}_s{state_s}.bin', dtype='<u2').astype('<u4')
    kc = (kc << np.uint32(16)).view('<f4')
    vc = np.fromfile(f'gdn_v_{gidx}_s{state_s}.bin', dtype='<u2').astype('<u4')
    vc = (vc << np.uint32(16)).view('<f4')
    zc = np.fromfile(f'gdn_z_{gidx}_s{state_s}.bin', dtype='<u2').astype('<u4')
    zc = (zc << np.uint32(16)).view('<f4')
    g = np.fromfile(f'gdn_g_{gidx}_s{state_s}.bin', dtype='<f4')
    beta = np.fromfile(f'gdn_beta_{gidx}_s{state_s}.bin', dtype='<f4')
    Dd, Hq, Hv = 128, 16, 48
    qm = qc.reshape(Hq, Dd).astype(np.float64); km = kc.reshape(Hq, Dd).astype(np.float64)
    vm = vc.reshape(Hv, Dd).astype(np.float64); zm = zc.reshape(Hv, Dd)
    def l2norm(xm): return xm/np.sqrt((xm*xm).sum(axis=-1, keepdims=True)+1e-6)
    kn = l2norm(km); qn = l2norm(qm)
    scale = 1.0/np.sqrt(Dd)
    st = state.reshape(Hv, Dd, Dd)
    o = np.zeros((Hv, Dd), np.float64)
    for vh in range(Hv):
        qh = vh//3
        alpha = float(np.exp(g[vh])); bta = float(beta[vh])
        partial = st[vh] @ kn[qh]
        delta = bta*(vm[vh] - alpha*partial)
        st_new = alpha*st[vh] + np.outer(delta, kn[qh])
        o[vh] = st_new @ qn[qh] * scale
    n_off, _, _ = obj_of(f'text/layers/{layer}/gdn/norm')
    normw = read_bf16_obj(n_off, Dd)
    inv2 = 1.0/np.sqrt(np.mean(o.astype(np.float64)**2, axis=1, keepdims=True)+1e-6)
    on = (o*inv2*normw[None,:]*silu(zm)).ravel().astype(np.float32)
    out_off, out_sh, out_fmt = obj_of(f'text/layers/{layer}/gdn/output')
    return matmul_quant(out_off, out_sh[0], 6144, out_fmt, on)

real_layers = [l for l in range(64) if l not in {3,7,11,15,19,23,27,31,35,39,43,47,51,55,59,63}]
for layer in real_layers:
    gidx = sum(1 for x in range(layer) if x not in {3,7,11,15,19,23,27,31,35,39,43,47,51,55,59,63})
    xin_all = get_all('gdn-in', layer)
    gdn_all = get_all('gdn', layer)
    mlp_all = get_all('mlp', layer)
    if len(xin_all) < 2 or len(gdn_all) < 2:
        print(f'layer {layer}: no decode record'); continue
    xin = xin_all[1][0].astype(np.float32)
    eng_gdn = gdn_all[1][0].astype(np.float32)
    eng_mlp = mlp_all[1][0].astype(np.float32)
    # decode 步1 的文件: gidx0=s1, gidx>=1 是 s2 (seen_pos 初始 -1 的一次性偏移)
    state_s = 1 if os.path.exists(f'gdn_state_in_{gidx}_s1.bin') else 2
    state = np.fromfile(f'gdn_state_in_{gidx}_s{state_s}.bin', dtype='<f4')
    cpu_delta = gdn_mixer_cpu(xin, layer, gidx, state, state_s)
    # gdn dump = x + o_proj? 看 debug: gdn tag 是 mixer 输出 (= x + delta)
    cgd = cos(cpu_delta + xin, eng_gdn)   # gdn tag = mixer+residual 后的 x
    # FFN: 用引擎 gdn 输出喂 CPU ffn
    cpu_mlp = ffn_cpu(eng_gdn, layer)
    cm = cos(cpu_mlp, eng_mlp)
    flag = ''
    if cgd < 0.9 or cm < 0.9: flag = '  <<< DIVERGE'
    print(f'layer {layer:2d} (gidx {gidx:2d}): gdn_delta cos={cgd:.5f} | ffn cos={cm:.5f}{flag}')
    if flag: break