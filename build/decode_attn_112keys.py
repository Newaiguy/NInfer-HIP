# 112-token cache 下 DECODE attention CPU 复算（同 run 22:14, ids_long + 2 decode）
# 引擎: decode qn(pos112) 读 cache[0..111] (prefill kn/v, rope pos0..111) + 当前 kn/v(pos112)
# => 113 keys 全因果。验证 decode 多 key 读取是否正确。
import numpy as np
def bf(name):
    u = np.fromfile(name, dtype='<u2').reshape(-1).astype('<u4')
    return (u << np.uint32(16)).view('<f4')
def cos(a, b):
    a = np.asarray(a, np.float64).ravel(); b = np.asarray(b, np.float64).ravel()
    return float(np.dot(a, b) / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-30))

Hq, Hkv, D = 24, 4, 256
scale = 1.0 / np.sqrt(D)

# prefill cache: kn/v [t][head][d], T=112 (rope pos0..111)
kn_p = bf('attn_kn_pre.bin').reshape(112, Hkv, D).astype(np.float64)
v_p  = bf('attn_v_pre.bin').reshape(112, Hkv, D).astype(np.float64)
# decode 当前步: qn/kn/v [1][head][d], rope pos112
qn_d = bf('attn_qn_dec.bin').reshape(1, Hq, D).astype(np.float64)[0]
kn_d = bf('attn_kn_dec.bin').reshape(1, Hkv, D).astype(np.float64)[0]
v_d  = bf('attn_v_dec.bin').reshape(1, Hkv, D).astype(np.float64)[0]
a_eng = bf('attn_a_raw_dec.bin').reshape(1, Hq, D).astype(np.float64)[0]
print('decode pos_rope=%d (expect 112)' % np.fromfile('attn_rope_dec.bin', dtype='<i4')[0])

a = np.zeros((Hq, D), np.float64)
maxerr, worst = 0.0, None
for qh in range(Hq):
    kh = qh // (Hq // Hkv)
    keys = np.concatenate([kn_p[:, kh], kn_d[kh][None, :]], axis=0)  # 113 keys
    vals = np.concatenate([v_p[:, kh], v_d[kh][None, :]], axis=0)
    sc = qn_d[qh] @ keys.T * scale
    sc -= sc.max()
    w = np.exp(sc); w /= w.sum()
    a[qh] = w @ vals
    e = abs(cos(a[qh], a_eng[qh]) - 1.0)
    if e > maxerr: maxerr, worst = e, qh
print('decode 113-key attention cos=%.10f worst_qh=%d maxerr=%.2e' % (cos(a, a_eng), worst, maxerr))
for qh in [0, 1, 5, 6, 11, 12, 17, 23]:
    print('  qh=%2d cos=%.8f' % (qh, cos(a[qh], a_eng[qh])))
print('norm engine=%.4f cpu=%.4f' % (np.linalg.norm(a_eng), np.linalg.norm(a)))

# 对照: 若引擎只读了 2 keys (pos0 + pos112) 会怎样？衡量这种偏差幅度
a2 = np.zeros((Hq, D), np.float64)
for qh in range(Hq):
    kh = qh // (Hq // Hkv)
    keys = np.concatenate([kn_p[:1, kh], kn_d[kh][None, :]])
    vals = np.concatenate([v_p[:1, kh], v_d[kh][None, :]])
    sc = qn_d[qh] @ keys.T * scale
    sc -= sc.max(); w = np.exp(sc); w /= w.sum()
    a2[qh] = w @ vals
print('if-only-2keys vs engine cos=%.6f  vs 113key cos=%.6f' % (cos(a2, a_eng), cos(a, a_eng)))