# 16-token prefill attention CPU 复算（paris, 新 exe 数值验证）
import numpy as np
def bf(name):
    u = np.fromfile(name, dtype='<u2').reshape(-1).astype('<u4')
    return (u << np.uint32(16)).view('<f4')
def cos(a, b):
    a = np.asarray(a, np.float64).ravel(); b = np.asarray(b, np.float64).ravel()
    return float(np.dot(a, b) / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-30))
Hq, Hkv, D, T = 24, 4, 256, 16
scale = 1.0 / np.sqrt(D)
B = 'D:/ninfer-hip-migrate/build/'
qn = bf(B+'attn_qn_pre.bin').reshape(T, Hq, D).astype(np.float64)
kn = bf(B+'attn_kn_pre.bin').reshape(T, Hkv, D).astype(np.float64)
v  = bf(B+'attn_v_pre.bin').reshape(T, Hkv, D).astype(np.float64)
a_eng = bf(B+'attn_a_raw_pre.bin').reshape(T, Hq, D).astype(np.float64)
a = np.zeros((T, Hq, D), np.float64)
for t in range(T):
    for qh in range(Hq):
        kh = qh // (Hq // Hkv)
        sc = qn[t, qh] @ kn[:t+1, kh].T * scale
        sc -= sc.max(); w = np.exp(sc); w /= w.sum()
        a[t, qh] = w @ v[:t+1, kh]
c = cos(a, a_eng)
print('paris prefill attention cos=%.10f' % c)
for t in [0, 7, 15]:
    print('  t=%d qh=0 %.8f qh=23 %.8f' % (t, cos(a[t,0],a_eng[t,0]), cos(a[t,23],a_eng[t,23])))