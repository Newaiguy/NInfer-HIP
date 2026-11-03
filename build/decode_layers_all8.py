# 同 run decode 逐层全验证（layer_all9.bin, T=1 prefill + 3 decode steps）
# decode step1 = visit[1] (prefill visit[0] T=1)
# 每层: CPU gdn_mixer(x_in, engine conv输出, engine state) -> 对比 engine gdn; 再 CPU FFN -> 对比 engine mlp
import numpy as np, struct, os, sys

exec(open('layer_bisect.py').read().split('if __name__')[0])
exec(open('gdn_chain_isolate.py').read().split('layer=0')[0])

D = open('layer_all9.bin','rb').read()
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
def cos(a,b):
    a=np.asarray(a,np.float64).ravel(); b=np.asarray(b,np.float64).ravel()
    return float(np.dot(a,b)/max(np.linalg.norm(a)*np.linalg.norm(b),1e-30))
def silu(x): return x/(1+np.exp(-x))

# decode step1 输入: embedding 的 visit[1]
emb = get_all('embed', -1)
print('embed visits:', [v.shape for v in emb])
x1 = emb[1][0].astype(np.float32)  # decode step1 输入 (embedding of 9419)
print('decode step1 input norm:', np.linalg.norm(x1))

real_attn = {3,7,11,15,19,23,27,31,35,39,43,47,51,55,59,63}
gidx = 0
for layer in range(64):
    if layer in real_attn:
        # attention 层: CPU 复算需要 cache; 用 engine 的 attn dump 跳过? 这里先打标记
        # attn-in (norm_control 后) 与 attn (mixer 后) 都有 dump
        attn_in = get_all('attn-in', layer)
        attn_out = get_all('attn', layer)
        if len(attn_in) < 2: print(f'layer {layer}: no decode attn dump'); break
        x_after_mix = attn_out[1][0].astype(np.float32)
        print(f'layer {layer:2d} (ATTN): skip CPU (needs cache), engine attn-out norm={np.linalg.norm(x_after_mix):.2f}')
        # FFN
        mlp_in = x_after_mix
        eng_mlp = get_all('mlp', layer)[1][0].astype(np.float32)
        cpu_mlp = ffn_cpu(mlp_in, layer)
        cm = cos(cpu_mlp, eng_mlp)
        print(f'         FFN cos={cm:.6f}{"  <<< DIVERGE" if cm < 0.9 else ""}')
        if cm < 0.9: break
        x1 = cpu_mlp
        continue
    # GDN 层
    xin = get_all('gdn-in', layer)[1][0].astype(np.float32)
    eng_gdn = get_all('gdn', layer)[1][0].astype(np.float32)
    # 用 engine conv 输出 + state 复算 mixer (隔离: 验证 conv 之后的环节)
    state_s = 1
    st = np.fromfile(f'gdn_state_in_{gidx}_s{state_s}.bin', dtype='<f4')
    # gdn_mixer_cpu from decode_step1_full.py: 需要 h? 直接用它
    k = 5120
    in_off, in_sh, _ = obj_of(f'text/layers/{layer}/input_norm')
    inw = read_bf16_obj(in_off, k)
    inv = 1.0/np.sqrt(np.mean(xin.astype(np.float64)**2) + 1e-6)
    h = xin.astype(np.float32) * float(inv) * (inw + 1.0)
    def proj(bk, rows):
        off, sh, fmt = obj_of(bk)
        return matmul_quant(off, rows, k, fmt, h)
    # q/k/v/z: 用 CPU 投影? 不, 用 engine 的 conv dump (隔离 conv 之后的环节)
    qc = bf(f'gdn_q_{gidx}_s{state_s}.bin').astype(np.float64)
    kc = bf(f'gdn_k_{gidx}_s{state_s}.bin').astype(np.float64)
    vc = bf(f'gdn_v_{gidx}_s{state_s}.bin').astype(np.float64)
    zc = bf(f'gdn_z_{gidx}_s{state_s}.bin').astype(np.float64)
    g = np.fromfile(f'gdn_g_{gidx}_s{state_s}.bin', dtype='<f4').astype(np.float64)
    bta = np.fromfile(f'gdn_beta_{gidx}_s{state_s}.bin', dtype='<f4').astype(np.float64)
    Dd, Hq, Hv = 128, 16, 48
    qm = qc.reshape(Hq, Dd); km = kc.reshape(Hq, Dd); vm = vc.reshape(Hv, Dd); zm = zc.reshape(Hv, Dd)
    def l2norm(xm): return xm/np.sqrt((xm*xm).sum(axis=-1,keepdims=True)+1e-6)
    kn = l2norm(km); qn = l2norm(qm)
    scale = 1.0/np.sqrt(Dd)
    st_mat = st.reshape(Hv, Dd, Dd)
    o = np.zeros((Hv, Dd), np.float64)
    for vh in range(Hv):
        qh = vh//3
        alpha = float(np.exp(g[vh])); bv = float(bta[vh])
        partial = st_mat[vh] @ kn[qh]
        delta = bv*(vm[vh] - alpha*partial)
        o[vh] = (alpha*st_mat[vh] + np.outer(delta, kn[qh])) @ qn[qh] * scale
    n_off, _, _ = obj_of(f'text/layers/{layer}/gdn/norm')
    normw = read_bf16_obj(n_off, Dd)
    inv2 = 1.0/np.sqrt(np.mean(o.astype(np.float64)**2, axis=1, keepdims=True)+1e-6)
    on = (o*inv2*normw[None,:]*silu(zm)).ravel().astype(np.float32)
    out_off, out_sh, out_fmt = obj_of(f'text/layers/{layer}/gdn/output')
    delta = matmul_quant(out_off, out_sh[0], 6144, out_fmt, on)
    cpu_gdn = (xin.astype(np.float32) + delta)
    cg = cos(cpu_gdn, eng_gdn)
    # FFN
    cpu_mlp = ffn_cpu(cpu_gdn, layer)
    eng_mlp = get_all('mlp', layer)[1][0].astype(np.float32)
    cm = cos(cpu_mlp, eng_mlp)
    flag = ''
    if cg < 0.9 or cm < 0.9: flag = '  <<< DIVERGE'
    print(f'layer {layer:2d} (gidx {gidx:2d}): gdn cos={cg:.6f} | ffn cos={cm:.6f}{flag}')
    if flag:
        print('  xin norm=%.2f |cpu_gdn|norm=%.2f |eng_gdn|norm=%.2f' % (np.linalg.norm(xin), np.linalg.norm(cpu_gdn), np.linalg.norm(eng_gdn)))
        break
    gidx += 1
    x1 = cpu_mlp