# 连续 CPU 前向（CPU 输出喂下一层）对比引擎 layers_fix.bin 每层，观察累积 cos 趋势。
# 一次跑完 0..63 层。GDN / FFN / attention 全部 CPU 实现（pos=0 时 rope 恒等）。
import struct, numpy as np, json, sys

exec(open('layer_bisect.py').read().split('if __name__')[0])

ATTN_LAYERS = {3,7,11,15,19,23,27,31,35,39,43,47,51,55,59,63}

def attn_cpu(x_in, layer):
    """x[5120] -> attention mixer 输出 (含残差)。pos=0 -> rope 恒等。"""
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
    # attention: 单 token pos0, 无历史 -> a[h] = v[hkv], T=1 (不乘 softmax 权重)
    a = np.zeros((Hq, D), np.float64)
    for h in range(Hq):
        a[h] = vm[h // (Hq // Hkv)]
    a = a * (1.0/(1.0+np.exp(-gm)))   # sigmoid gate
    o_off, o_sh, o_fmt = obj_of(f'text/layers/{layer}/attention/output')
    out = matmul_quant(o_off, o_sh[0], Hq*D, o_fmt, a.astype(np.float32).ravel())
    return x_in.astype(np.float32) + out

def main():
    x = dump_cols('embed', -1).astype(np.float32)
    print('start: embed cos vs eng embed = 1.0')
    for layer in range(64):
        if layer in ATTN_LAYERS:
            cpu_out = attn_cpu(x, layer)
        else:
            cpu_out = gdn_forward_cpu(x, layer)
        eng = dump_cols('attn' if layer in ATTN_LAYERS else 'gdn', layer).astype(np.float32)
        c = cos(cpu_out, eng)
        # mlp
        cpu_mlp = ffn_cpu(cpu_out, layer)
        eng_mlp = dump_cols('mlp', layer).astype(np.float32)
        cm = cos(cpu_mlp, eng_mlp)
        flag = ''
        if not np.isfinite(c) or c < 0.9 or not np.isfinite(cm) or cm < 0.9:
            flag = ' <<< DIVERGENCE'
        print(f'layer {layer:2d} {"attn" if layer in ATTN_LAYERS else "gdn "}: mixer cos={c:.6f} mlp cos={cm:.6f}{flag}')
        if flag:
            return
        x = cpu_mlp  # CPU 输出喂下一层
    # final
    eng_final = dump_cols('final-pre', 98).astype(np.float32)
    print('final cos(CPU x, eng final-pre) =', cos(x, eng_final))

if __name__ == '__main__':
    main()