# 多步 decode attention 验证: s0(pos1) / s1(pos2) / s2(pos3)
# 每步 cache = prefill(1) + 前面所有 decode step 的 KV
# prefill KV: attn_kn_pre.bin / attn_v_pre.bin (pos0, rope 恒等=post-rope)
# decode step KV: attn_kn_dec_s%d / attn_v_dec_s%d (kernel append 前的 post-rope K + raw V)
# q: attn_qn_dec_s%d (post-rope)
import numpy as np

def bf(n):
    u = np.frombuffer(open(n, 'rb').read(), dtype='<u2').astype('<u4')
    return (u << np.uint32(16)).view('<f4')

def cos(a, b):
    a = np.asarray(a, np.float64).ravel(); b = np.asarray(b, np.float64).ravel()
    return float(np.dot(a, b) / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-30))

# prefill cache row
k_pre = bf('attn_kn_pre.bin').reshape(4, 256)   # [kv_head][dim] post-rope (pos0=identity)
v_pre = bf('attn_v_pre.bin').reshape(4, 256)

for step in range(3):
    q = bf('attn_qn_dec_s%d.bin' % step).reshape(24, 256)   # [q_head][dim] post-rope
    kn = bf('attn_kn_dec_s%d.bin' % step).reshape(4, 256)   # post-rope
    vv = bf('attn_v_dec_s%d.bin' % step).reshape(4, 256)    # raw
    a_eng = bf('attn_a_raw_dec_s%d.bin' % step).reshape(24, 256)
    # build cache: [prefill, s0..s_{step-1}, current]
    K = [k_pre] + [bf('attn_kn_dec_s%d.bin' % i).reshape(4, 256) for i in range(step)] + [kn]
    V = [v_pre] + [bf('attn_v_dec_s%d.bin' % i).reshape(4, 256) for i in range(step)] + [vv]
    K = np.stack(K)  # [pos][kv_head][dim]
    V = np.stack(V)
    np_ = len(K)
    # GQA attention: qh -> kvh = qh//6
    scale = 1.0 / np.sqrt(256.0)
    out = np.zeros((24, 256), np.float64)
    for qh in range(24):
        kvh = qh // 6
        qq = q[qh]
        scores = np.array([np.dot(K[p, kvh, :], qq) for p in range(np_)]) * scale
        w = np.exp(scores - scores.max()); w /= w.sum()
        out[qh] = sum(np.dot(V[p, kvh, :], w[p]) for p in range(np_))
    c = cos(out, a_eng)
    print('step%d (pos=%d): cache_len=%d CPU vs 引擎: cos=%.8f normratio=%.4f' %
          (step, step + 1, np_, c, np.linalg.norm(out) / np.linalg.norm(a_eng)))