# GDN decode 多步 state 更新对拍：CPU 用 s1 的 state + q/k/v/g/beta 更新，对比引擎 s2 的 state_in。
# 若匹配 → state 更新正确；若不匹配 → 找到循环根因。
# state 布局: [48(value_head), 128(dv), 128(dk)] fp32
# 更新公式: partial[vh] = state[vh] @ kn[qh]; delta = beta[vh]*(v - alpha[vh]*partial)
#           state_new[vh] = alpha[vh]*state[vh] + outer(delta, kn[qh]); alpha=exp(g[vh])
# 输出: o[vh] = state_new[vh] @ qn[qh] * scale
import numpy as np, sys

def bf(name):
    u = np.fromfile(name, dtype='<u2')
    return (u.astype('<u4') << np.uint32(16)).view('<f4').ravel()

def cos(a, b):
    a = np.asarray(a, np.float64).ravel(); b = np.asarray(b, np.float64).ravel()
    return float(np.dot(a, b) / max(np.sqrt(np.dot(a, a)) * np.sqrt(np.dot(b, b)), 1e-30))

def l2norm(xm): return xm / np.sqrt((xm*xm).sum(axis=-1, keepdims=True) + 1e-6)

Dd, Hq, Hv = 128, 16, 48
scale = 1.0/np.sqrt(Dd)

gidx = int(sys.argv[1]) if len(sys.argv) > 1 else 0
s = int(sys.argv[2]) if len(sys.argv) > 2 else 1

qc = bf(f'gdn_q_{gidx}_s{s}.bin').reshape(Hq, Dd)
kc = bf(f'gdn_k_{gidx}_s{s}.bin').reshape(Hq, Dd)
vc = bf(f'gdn_v_{gidx}_s{s}.bin').reshape(Hv, Dd)
g  = np.fromfile(f'gdn_g_{gidx}_s{s}.bin', dtype='<f4')
beta = np.fromfile(f'gdn_beta_{gidx}_s{s}.bin', dtype='<f4')
st1 = np.fromfile(f'gdn_state_in_{gidx}_s{s}.bin', dtype='<f4').reshape(Hv, Dd, Dd)
st2 = np.fromfile(f'gdn_state_in_{gidx}_s{s+1}.bin', dtype='<f4').reshape(Hv, Dd, Dd)
o_eng = bf(f'gdn_o_{gidx}_s{s}.bin').reshape(Hv, Dd)

kn = l2norm(kc.astype(np.float64))
qn = l2norm(qc.astype(np.float64))
st_new = np.zeros_like(st1, dtype=np.float64)
o_cpu = np.zeros((Hv, Dd), np.float64)
for vh in range(Hv):
    qh = vh // 3
    alpha = float(np.exp(g[vh])); bta = float(beta[vh])
    partial = st1[vh].astype(np.float64) @ kn[qh]
    delta = bta * (vc[vh].astype(np.float64) - alpha * partial)
    st_new[vh] = alpha * st1[vh].astype(np.float64) + np.outer(delta, kn[qh])
    o_cpu[vh] = (st_new[vh] @ qn[qh]) * scale

c_state = cos(st_new, st2)
c_o = cos(o_cpu, o_eng)
print(f'gidx={gidx} step{s}->{s+1}: state_new vs eng state_in cos={c_state:.6f} | o vs eng o cos={c_o:.6f}')
if c_state < 0.99:
    # 找差异最大的 head
    dh = [cos(st_new[h], st2[h]) for h in range(Hv)]
    print('  最差 head:', int(np.argmin(dh)), f'cos={min(dh):.5f} 最好 head:', int(np.argmax(dh)), f'cos={max(dh):.5f}')
    # 检查 alpha/beta 极端值
    print('  g range:', g.min(), g.max(), 'beta range:', beta.min(), beta.max(), 'exp(g) range:', np.exp(g).min(), np.exp(g).max())
