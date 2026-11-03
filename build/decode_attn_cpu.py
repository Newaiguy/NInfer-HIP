# decode 第 1 步 (pos=133, window=134 keys) attention CPU 参考 vs 引擎 attn_a_raw_dec.
# 布局 (已用 window=1 特例验证): 所有 dump 均 token-major [t][h][d].
#   qn_dec[1,24,256] rope 后 q; cache K/V:
#   keys 0..132 = attn_kn_pre/v_pre reshape(133,4,256)
#   key 133     = attn_kn_dec/v_dec reshape(1,4,256)
import numpy as np

def bf16(name):
    u = np.fromfile(name, dtype='<u2')
    return (u.astype('<u4') << np.uint32(16)).view('<f4')

def cos(a, b):
    a = np.asarray(a, np.float64).ravel(); b = np.asarray(b, np.float64).ravel()
    return float(np.dot(a, b) / max(np.sqrt(np.dot(a, a)) * np.sqrt(np.dot(b, b)), 1e-30))

q  = bf16('attn_qn_dec.bin').reshape(1, 24, 256)
a_raw = bf16('attn_a_raw_dec.bin').reshape(1, 24, 256)   # [t, h, d]
kn_pre = bf16('attn_kn_pre.bin').reshape(133, 4, 256)
v_pre  = bf16('attn_v_pre.bin').reshape(133, 4, 256)
kn_dec = bf16('attn_kn_dec.bin').reshape(1, 4, 256)
v_dec  = bf16('attn_v_dec.bin').reshape(1, 4, 256)

Hq, Hkv = 24, 4
scale = 1.0 / 16.0
K = np.concatenate([kn_pre, kn_dec], axis=0)   # [134, 4, 256]
V = np.concatenate([v_pre, v_dec], axis=0)     # [134, 4, 256]
qh = q[0]                                      # [24, 256]
cs = []
for h in range(Hq):
    kv = h // (Hq // Hkv)
    s = (K[:, kv, :] @ qh[h]) * scale
    mx = s.max()
    w = np.exp(s - mx)
    w /= w.sum()
    a_cpu = (w[:, None] * V[:, kv, :]).sum(axis=0)
    c = cos(a_cpu, a_raw[0, h])
    cs.append(c)
    if h < 8 or c < 0.99:
        print(f'h{h:2d} kv={kv} cos={c:.5f} top_keys={np.argsort(-s)[:5]}')
print('平均 cos =', round(sum(cs)/Hq, 5), ' min =', round(min(cs), 5), ' max =', round(max(cs), 5))