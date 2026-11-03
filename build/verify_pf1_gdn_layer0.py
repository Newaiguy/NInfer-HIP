# 1-token prefill GDN layer0 scan CPU 对拍 (stateprobe run 10:03)
# 引擎 dump: gdn_q/k/v_pf(conv后) gdn_g/beta_pf gdn_o_0_s0(scan输出 o)
# CPU: 从零 state, 用引擎给的 q/k/v/g/beta 做单步 scan -> o
import numpy as np, os
os.chdir('D:/ninfer-hip-migrate/build')
exec(open('layer_bisect.py').read().split('if __name__')[0])
def cos(a, b):
    a = np.asarray(a, np.float64).ravel(); b = np.asarray(b, np.float64).ravel()
    return float(np.dot(a, b) / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-30))
def bf16_file(n, shp):
    u = np.frombuffer(open(n, 'rb').read(), dtype='<u2').astype('<u4')
    return (u << np.uint32(16)).view('<f4').reshape(*shp)

q_eng = bf16_file('gdn_q_pf.bin', (1, 2048)).astype(np.float64)
k_eng = bf16_file('gdn_k_pf.bin', (1, 2048)).astype(np.float64)
v_eng = bf16_file('gdn_v_pf.bin', (1, 6144)).astype(np.float64)
o_eng = bf16_file('gdn_o_0_s0.bin', (1, 6144)).astype(np.float64)
g_eng = np.fromfile('gdn_g_pf.bin', dtype='<f4').astype(np.float64)
bt_eng = np.fromfile('gdn_beta_pf.bin', dtype='<f4').astype(np.float64)
print('引擎: q=%.3f k=%.3f v=%.3f o=%.3f' % (np.linalg.norm(q_eng), np.linalg.norm(k_eng), np.linalg.norm(v_eng), np.linalg.norm(o_eng)))

Hq, Hv, Dd = 16, 48, 128
def l2norm(xm): return xm / np.sqrt((xm * xm).sum(axis=-1, keepdims=True) + 1e-6)
qm = q_eng.reshape(Hq, Dd); km = k_eng.reshape(Hq, Dd); vm = v_eng.reshape(Hv, Dd)
kn = l2norm(km); qn = l2norm(qm)
scale = 1.0 / np.sqrt(Dd)
# 零初始 state, 单 token sweep: state = delta⊗kn; o[vh] = (state @ qn) * scale
st = np.zeros((Hv, Dd))
o_cpu = np.zeros((Hv, Dd))
for vh in range(Hv):
    qh = vh // (Hv // Hq)
    alpha = float(np.exp(g_eng[vh]))
    partial = st[vh] @ kn[qh]
    delta = bt_eng[vh] * (vm[vh] - alpha * partial)
    st[vh] = delta * kn[qh]          # state0=0 -> alpha*0=0, state = outer(delta,kn)
    o_cpu[vh] = (st[vh] @ qn[qh]) * scale
print('CPU o norm=%.3f' % np.linalg.norm(o_cpu))
c = cos(o_cpu, o_eng)
print('CPU scan o vs 引擎: cos=%.8f normratio=%.4f' % (c, np.linalg.norm(o_cpu) / np.linalg.norm(o_eng)))
print('o_cpu[:6]=', np.round(o_cpu.ravel()[:6], 5))
print('o_eng[:6]=', np.round(o_eng.ravel()[:6], 5))