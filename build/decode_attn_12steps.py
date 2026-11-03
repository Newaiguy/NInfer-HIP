# 12-step decode attention CPU 复算（同 run attn112c.log, ids_long 112-token prefill + 12 decode）
# 验证 decode 自己写入 cache 的行被后续步正确读回
# cache 累积: prefill 112 (kn_p/v_p, rope 0..111) + decode step t (kn_dec_s{t}/v_dec_s{t}, rope 112+t)
# step t 读 cache[0 .. 112+t]（causal 全可见）
import numpy as np, os

def bf(name):
    u = np.fromfile(name, dtype='<u2').reshape(-1).astype('<u4')
    return (u << np.uint32(16)).view('<f4')
def cos(a, b):
    a = np.asarray(a, np.float64).ravel(); b = np.asarray(b, np.float64).ravel()
    return float(np.dot(a, b) / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-30))

Hq, Hkv, D = 24, 4, 256
scale = 1.0 / np.sqrt(D)
B = 'D:/ninfer-hip-migrate/build/'

kn_p = bf(B+'attn_kn_pre.bin').reshape(112, Hkv, D).astype(np.float64)
v_p  = bf(B+'attn_v_pre.bin').reshape(112, Hkv, D).astype(np.float64)

# 累积 cache
kn_all = [kn_p]; v_all = [v_p]
results = []
for t in range(12):
    kn_t = bf(B+f'attn_kn_dec_s{t}.bin').reshape(1, Hkv, D).astype(np.float64)
    v_t  = bf(B+f'attn_v_dec_s{t}.bin').reshape(1, Hkv, D).astype(np.float64)
    qn_t = bf(B+f'attn_qn_dec_s{t}.bin').reshape(1, Hq, D).astype(np.float64)[0]
    a_eng = bf(B+f'attn_a_raw_dec_s{t}.bin').reshape(1, Hq, D).astype(np.float64)[0]
    rope = np.fromfile(B+f'attn_rope_dec_s{t}.bin', dtype='<i4')[0]
    kn_all.append(kn_t); v_all.append(v_t)
    K = np.concatenate(kn_all, axis=0)   # [112+t+1, Hkv, D]
    V = np.concatenate(v_all, axis=0)
    a = np.zeros((Hq, D), np.float64)
    worst = 0.0
    for qh in range(Hq):
        kh = qh // (Hq // Hkv)
        sc = qn_t[qh] @ K[:, kh].T * scale
        sc -= sc.max()
        w = np.exp(sc); w /= w.sum()
        a[qh] = w @ V[:, kh]
        worst = max(worst, abs(cos(a[qh], a_eng[qh]) - 1.0))
    c = cos(a, a_eng)
    results.append((t, rope, c, worst))
    print(f'step{t:2d} rope={rope:4d} nkeys={len(K):4d} cos={c:.8f} worst_qh_err={worst:.2e}')
