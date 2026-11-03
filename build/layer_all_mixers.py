# 全 64 层 mixer 独立验证: 每层用引擎 mlp 输出(或 embed)为输入, CPU 算 mixer, 对比引擎 mixer 输出.
# 找任何 <0.9 的层 (真 bug)。GDN + attention 全覆盖。
import struct, numpy as np, json, sys

exec(open('layer_bisect.py').read().split('if __name__')[0])

ATTN_LAYERS = {3,7,11,15,19,23,27,31,35,39,43,47,51,55,59,63}

def attn_cpu(x_in, layer):
    an_off, an_sh, _ = obj_of(f'text/layers/{layer}/input_norm')
    anw = read_bf16_obj(an_off, 5120)
    inv = 1.0/np.sqrt(np.mean(x_in.astype(np.float64)**2) + 1e-6)
    h = x_in.astype(np.float32) * float(inv) * (anw + 1.0)
    q_off, q_sh, q_fmt = obj_of(f'text/layers/{layer}/attention/query')
    k_off, k_sh, k_fmt = obj_of(f'text/layers/{layer}/attention/key')
    v_off, v_sh, v_fmt = obj_of(f'text/layers/{layer}/attention/value')
    g_off, g_sh, g_fmt = obj_of(f'text/layers/{layer}/attention/gate')
    q = matmul_quant(q_off, q_sh[0], 5120, q_fmt, h)
    k = matmul_quant(k_off, k_sh[0], 5120, k_fmt, h)
    v = matmul_quant(v_off, v_sh[0], 5120, v_fmt, h)
    gate = matmul_quant(g_off, g_sh[0], 5120, g_fmt, h)
    Hq, Hkv, D = 24, 4, 256
    qm = q.reshape(Hq, D).astype(np.float64); km = k.reshape(Hkv, D).astype(np.float64)
    vm = v.reshape(Hkv, D).astype(np.float64); gm = gate.reshape(Hq, D).astype(np.float64)
    qn_off, qn_sh, _ = obj_of(f'text/layers/{layer}/attention/query_norm')
    kn_off, kn_sh, _ = obj_of(f'text/layers/{layer}/attention/key_norm')
    qnw = read_bf16_obj(qn_off, qn_sh[0]); knw = read_bf16_obj(kn_off, kn_sh[0])
    def rmsnorm_unit(xm, w):
        i2 = 1.0/np.sqrt(np.mean(xm**2, axis=1, keepdims=True) + 1e-6)
        return xm * i2 * (w + 1.0)
    qn = rmsnorm_unit(qm, qnw.astype(np.float64))
    kn = rmsnorm_unit(km, knw.astype(np.float64))
    a = np.zeros((Hq, D), np.float64)
    for h in range(Hq):
        a[h] = vm[h // (Hq // Hkv)]
    a = a * (1.0/(1.0+np.exp(-gm)))
    o_off, o_sh, o_fmt = obj_of(f'text/layers/{layer}/attention/output')
    out = matmul_quant(o_off, o_sh[0], Hq*D, o_fmt, a.astype(np.float32).ravel())
    return x_in.astype(np.float32) + out

def main():
    start = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    end = int(sys.argv[2]) if len(sys.argv) > 2 else 64
    bad = []
    for layer in range(start, end):
        if layer == 0:
            xin = dump_cols('embed', -1).astype(np.float32)
        else:
            xin = dump_cols('mlp', layer-1).astype(np.float32)
        try:
            if layer in ATTN_LAYERS:
                cpu_out = attn_cpu(xin, layer)
                eng = dump_cols('attn', layer).astype(np.float32)
                kind = 'attn'
            else:
                cpu_out = gdn_forward_cpu(xin, layer)
                eng = dump_cols('gdn', layer).astype(np.float32)
                kind = 'gdn'
            c = cos(cpu_out, eng)
            flag = ''
            if not np.isfinite(c) or c < 0.9:
                flag = ' <<< DIVERGENCE'
                bad.append(layer)
            print(f'layer {layer:2d} {kind}: cos={c:.6f}{flag}')
        except Exception as e:
            print(f'layer {layer:2d}: ERROR {e}')
            bad.append(layer)
    print('BAD layers:', bad)

if __name__ == '__main__':
    main()