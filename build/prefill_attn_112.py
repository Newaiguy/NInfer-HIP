# 112-key PREFILL attention CPU 复算（同 run 22:00:49, ids_long 112 token）
# dump 内存序 [d][head][t] (d 最快) => reshape(T, Hq, D)
# a[t,qh,:] = softmax(qn[t,qh] @ kn[:t,kh,:]^T * scale) @ v[:t,kh,:]  (causal)
import numpy as np
def bf(name):
    u = np.fromfile(name, dtype='<u2').reshape(-1).astype('<u4')
    return (u << np.uint32(16)).view('<f4')
def cos(a, b):
    a = np.asarray(a, np.float64).ravel(); b = np.asarray(b, np.float64).ravel()
    return float(np.dot(a, b) / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-30))

Hq, Hkv, D = 24, 4, 256
T = 112
scale = 1.0 / np.sqrt(D)

qn = bf('attn_qn_pre.bin').reshape(T, Hq, D).astype(np.float64)   # rope 后
kn = bf('attn_kn_pre.bin').reshape(T, Hkv, D).astype(np.float64)  # rope 后
v  = bf('attn_v_pre.bin').reshape(T, Hkv, D).astype(np.float64)
a_eng = bf('attn_a_raw_pre.bin').reshape(T, Hq, D).astype(np.float64)
cpos = np.fromfile('attn_pos_pre.bin', dtype='<i4')
rpos = np.fromfile('attn_rope_pre.bin', dtype='<i4')
print('cache_pos head/tail:', cpos[:5], cpos[-3:], 'rope head:', rpos[:5],
      'qn[0,0,:5]=%.5f' % qn[0, 0, 0])

a = np.zeros((T, Hq, D), np.float64)
maxerr = 0.0
worst = None
for t in range(T):
    for qh in range(Hq):
        kh = qh // (Hq // Hkv)
        nkeys = t + 1  # causal: keys 0..t
        sc = qn[t, qh] @ kn[:nkeys, kh].T * scale
        sc -= sc.max()
        w = np.exp(sc); w /= w.sum()
        a[t, qh] = w @ v[:nkeys, kh]
        e = abs(cos(a[t, qh], a_eng[t, qh]) - 1.0)
        if e > maxerr:
            maxerr = e; worst = (t, qh)
c = cos(a, a_eng)
print('prefill 112-key attention cos=%.10f  worst=(t=%d,qh=%d) maxerr=%.2e' % (c, worst[0], worst[1], maxerr))
for t in [0, 1, 15, 63, 111]:
    print('  t=%3d qh=0 cos=%.8f  qh=23 cos=%.8f' %
          (t, cos(a[t, 0], a_eng[t, 0]), cos(a[t, 23], a_eng[t, 23])))
print('norm engine=%.4f cpu=%.4f' % (np.linalg.norm(a_eng), np.linalg.norm(a)))