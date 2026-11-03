# Same-run CPU scan reference vs engine gdn_o (all dumps from 2026-10-16 08:26:34 single run).
# Math taken from recurrent.cuh:
#   qn = q / l2norm(q); kn = k / l2norm(k); alpha=expf(g)
#   T=1, state0=0: delta = beta*v; state = beta*v ⊗ kn; o = (state @ qn) * scale, scale=1/sqrt(128)
# Layout: q/k post-conv head-major [16,128]/[16,128], v [48,128]; g/beta fp32 [48].
import numpy as np

def load_bf(name):
    u = np.fromfile(name, dtype='<u2').astype('<u4')
    return (u << np.uint32(16)).view('<f4').ravel()

B = r'D:\ninfer-hip-migrate\build'
q = load_bf(B + r'\gdn_q.bin').reshape(16, 128)
k = load_bf(B + r'\gdn_k.bin').reshape(16, 128)
v = load_bf(B + r'\gdn_v.bin').reshape(48, 128)
g = np.fromfile(B + r'\gdn_g.bin', dtype='<f4').reshape(48)
beta = np.fromfile(B + r'\gdn_beta.bin', dtype='<f4').reshape(48)
o_eng = load_bf(B + r'\gdn_o.bin').reshape(48, 128)
on_eng = load_bf(B + r'\gdn_on.bin').reshape(48, 128)
qkv = load_bf(B + r'\gdn_qkv.bin')  # post-conv concat q(2048)+k(2048)+v(6144)

# sanity: gdn_qkv should equal concat(q,k,v)
cat = np.concatenate([q.ravel(), k.ravel(), v.ravel()])
print('qkv-concat diff L2:', float(np.abs(cat - qkv).max()), 'maxrel', float(np.max(np.abs(cat-qkv)/ (np.abs(qkv)+1e-6))))

EPS = 1e-6
def l2norm(x): return x / np.sqrt(np.sum(x*x, axis=-1, keepdims=True) + EPS)
qn = l2norm(q.astype(np.float64)); kn = l2norm(k.astype(np.float64))
scale = 1.0/np.sqrt(128)
qk_of_v = np.arange(48) // 3   # 3 value heads share 1 qk head (48/16)

o = np.zeros((48, 128), np.float64)
for vh in range(48):
    qh = qk_of_v[vh]
    state = np.outer(beta[vh] * v[vh].astype(np.float64), kn[qh])
    o[vh] = (state @ qn[qh]) * scale
o = o.astype(np.float32)

def coseq(a, b):
    a = a.ravel(); b = b.ravel()
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))

c = coseq(o, o_eng)
print('cos(CPU o, engine o) =', c)
print('CPU o[0:4,0:4]:', o[:4,:4])
print('ENG o[0:4,0:4]:', o_eng[:4,:4])
print('CPU o[40:44,0:4]:', o[40:44,:4])
print('ENG o[40:44,0:4]:', o_eng[40:44,:4])
print('per-head cos:')
ph = [coseq(o[i], o_eng[i]) for i in range(48)]
print('  min', min(ph), 'max', max(ph), 'heads<0.9:', sum(1 for x in ph if x < 0.9))
print('  heads<0.99:', sum(1 for x in ph if x < 0.99), 'heads<0.999:', sum(1 for x in ph if x < 0.999))
print('  worst 5 heads:', np.argsort(ph)[:5], [round(ph[i],4) for i in np.argsort(ph)[:5]])
