# CPU scan 数学隔离验证（decode 段）。
# 输入全部来自引擎 dump: post-conv q/k/v/z (BF16), g/beta (FP32), recurrent state (FP32),
# conv_state (BF16) + gdn-in[decode] (层输入 x). 只复现 scan + gated_rmsnorm + o_proj,
# 对比引擎 (gdn[decode] - gdn-in[decode]) delta.
# 同 run: layer_all5.bin + gdn_{q,k,v,z,g,beta}_{gidx}.bin + gdn_state_in_{gidx}.bin + conv_state_in_{gidx}.bin
import numpy as np, struct, sys
exec(open('layer_bisect.py').read().split('if __name__')[0])

def loadbf(n):
    u = np.fromfile(n, dtype='<u2').astype('<u4')
    return (u << np.uint32(16)).view('<f4')

D = open('layer_all5.bin', 'rb').read()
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

def gdn_scan_cpu(layer, gidx):
    """给定引擎 post-conv q/k/v/z + g/beta + state_in -> delta"""
    q = loadbf(f'gdn_q_{gidx}.bin').reshape(16, 128)     # [Hq=16, D=128]
    k = loadbf(f'gdn_k_{gidx}.bin').reshape(16, 128)
    v = loadbf(f'gdn_v_{gidx}.bin').reshape(48, 128)     # [Hv=48, D=128]
    z = loadbf(f'gdn_z_{gidx}.bin').reshape(48, 128)
    g = np.fromfile(f'gdn_g_{gidx}.bin', dtype='<f4')     # [48]
    beta = np.fromfile(f'gdn_beta_{gidx}.bin', dtype='<f4')  # [48]
    state_in = np.fromfile(f'gdn_state_in_{gidx}.bin', dtype='<f4').reshape(48, 128, 128)
    # scan
    Dd, Hq, Hv = 128, 16, 48
    qm = q.astype(np.float64); km = k.astype(np.float64); vm = v.astype(np.float64)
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
    # gated rmsnorm
    n_off, _, _ = obj_of(f'text/layers/{layer}/gdn/norm')
    normw = read_bf16_obj(n_off, Dd)
    inv2 = 1.0/np.sqrt(np.mean(o.astype(np.float64)**2, axis=1, keepdims=True)+1e-6)
    on = (o.astype(np.float64)*inv2*normw[None,:].astype(np.float64)*silu(z.astype(np.float64))).astype(np.float32).ravel()
    # o_proj
    out_off, out_sh, out_fmt = obj_of(f'text/layers/{layer}/gdn/output')
    return matmul_quant(out_off, out_sh[0], 6144, out_fmt, on)

def main():
    start = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    end = int(sys.argv[2]) if len(sys.argv) > 2 else 64
    gidx = 0
    for layer in range(64):
        if layer in {3,7,11,15,19,23,27,31,35,39,43,47,51,55,59,63}:
            continue
        if layer < start: gidx += 1; continue
        if layer >= end: break
        # gdn-in records are tagged by GDN compact index (gidx) in gdn_mix; gdn by real layer.
        xin_all = get_all('gdn-in', gidx)
        if len(xin_all) < 2:
            print(f'layer {layer} (gidx {gidx}): no decode record'); gidx += 1; continue
        xin = xin_all[1].astype(np.float32)
        cpu_delta = gdn_scan_cpu(layer, gidx)
        eng_delta = (get_all('gdn', layer)[1].astype(np.float32) - xin)
        c = cos(cpu_delta, eng_delta)
        print(f'layer {layer:2d} (gidx {gidx:2d}): delta cos={c:.6f} |cpu|={np.linalg.norm(cpu_delta):.4f} |eng|={np.linalg.norm(eng_delta):.4f}')
        if not np.isfinite(c) or c < 0.90:
            print(f'  >>> DIVERGENCE at decode GDN layer {layer}')
            return
        gidx += 1
    print('all decode GDN scan deltas match')

if __name__ == '__main__':
    main()