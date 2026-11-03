# 68-token prefill + decode 多步 attention 验证
# cache = prefill 68 个 KV + 前序 decode step 的 KV
# prefill KV: attn_kn_pre.bin [68,4,256] (pos0..67)
# decode step KV: attn_kn_dec_s%d (post-rope, [1,4,256]) / attn_v_dec_s%d (raw)
# q: attn_qn_dec_s%d (post-rope, [24,256]); 对比: attn_a_raw_dec_s%d (gate 前)
import numpy as np

def bf(n):
    u = np.frombuffer(open(n, 'rb').read(), dtype='<u2').astype('<u4')
    return (u << np.uint32(16)).view('<f4')

def cos(a, b):
    a = np.asarray(a, np.float64).ravel(); b = np.asarray(b, np.float64).ravel()
    return float(np.dot(a, b) / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-30))

k_pre = bf('attn_kn_pre.bin').reshape(68, 4, 256)   # [pos][kv_head][dim]
v_pre = bf('attn_v_pre.bin').reshape(68, 4, 256)
print('prefill KV: %d pos (68-token)' % len(k_pre))

for step in range(3):
    q = bf('attn_qn_dec_s%d.bin' % step).reshape(24, 256)
    kn = bf('attn_kn_dec_s%d.bin' % step).reshape(1, 4, 256)
    vv = bf('attn_v_dec_s%d.bin' % step).reshape(1, 4, 256)
    a_eng = bf('attn_a_raw_dec_s%d.bin' % step).reshape(24, 256)
    K = list(k_pre) + [bf('attn_kn_dec_s%d.bin' % i).reshape(4, 256) for i in range(step)] + [kn[0]]
    V = list(v_pre) + [bf('attn_v_dec_s%d.bin' % i).reshape(4, 256) for i in range(step)] + [vv[0]]
    K = np.stack(K); V = np.stack(V)
    np_ = len(K)
    scale = 1.0 / np.sqrt(256.0)
    out = np.zeros((24, 256), np.float64)
    for qh in range(24):
        kvh = qh // 6
        qq = q[qh]
        scores = np.array([np.dot(K[p, kvh, :], qq) for p in range(np_)]) * scale
        w = np.exp(scores - scores.max()); w /= w.sum()
        out[qh] = sum(np.dot(V[p, kvh, :], w[p]) for p in range(np_))
    c = cos(out, a_eng)
    print('step%d (pos=%d): cache_len=%d CPU vs 引擎: cos=%.8f normratio=%.4f %s' %
          (step, 68 + step, np_, c, np.linalg.norm(out) / np.linalg.norm(a_eng),
           'OK' if c > 0.999 else '**FAIL**'))
