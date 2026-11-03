# 跨步 GDN state 更新链验证 v2
# kernel 在 run_recurrent_sequence 里先 normalize key (L2 norm: /sqrt(sum(k^2)+1e-6))
# state_new = alpha*state + delta*key_norm
#   alpha = exp(g); partial = state @ key_norm; delta = beta*(v - alpha*partial)
# 验证: 复算 step t => step t+1 读取的 state_in
import numpy as np, os

def bf(name):
    u = np.fromfile(name, dtype='<u2').reshape(-1).astype('<u4')
    return (u << np.uint32(16)).view('<f4')
def cos(a, b):
    a = np.asarray(a, np.float64).ravel(); b = np.asarray(b, np.float64).ravel()
    return float(np.dot(a, b) / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-30))

B = 'D:/ninfer-hip-migrate/build/'
QK, V, D = 16, 48, 128
EPS = 1e-6
layer = 0
print('=== layer', layer, 'state update chain (k L2-normed) ===')
for t in range(1, 6):
    s_now = np.fromfile(B+f'gdn_state_in_{layer}_s{t}.bin', dtype='<f4').reshape(V, D, D).astype(np.float64)
    s_next = np.fromfile(B+f'gdn_state_in_{layer}_s{t+1}.bin', dtype='<f4').reshape(V, D, D).astype(np.float64)
    k = bf(B+f'gdn_k_{layer}_s{t}.bin').reshape(QK, D).astype(np.float64)
    v = bf(B+f'gdn_v_{layer}_s{t}.bin').reshape(V, D).astype(np.float64)
    g = np.fromfile(B+f'gdn_g_{layer}_s{t}.bin', dtype='<f4').reshape(V)
    beta = np.fromfile(B+f'gdn_beta_{layer}_s{t}.bin', dtype='<f4').reshape(V)
    # L2 norm per qk head
    kn = k / np.sqrt((k*k).sum(axis=1, keepdims=True) + EPS)
    group = V // QK
    s_calc = np.zeros_like(s_now)
    for vh in range(V):
        qkh = vh // group
        alpha = np.exp(float(g[vh]))
        partial = s_now[vh] @ kn[qkh]
        delta = float(beta[vh]) * (v[vh] - alpha * partial)
        s_calc[vh] = alpha * s_now[vh] + np.outer(delta, kn[qkh])
    c = cos(s_calc, s_next)
    print(f'step{t}->{t+1}: cos={c:.8f}  max_abs_diff={np.abs(s_calc-s_next).max():.2e}')
