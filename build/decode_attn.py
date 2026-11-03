# decode attention CPU 复算（同 run 15:07）
# decode qn(pos1, rope1) attends to cache[pos0] = prefill kn/v (rope0)
# causal_softmax_attention: a = softmax(qn@kn^T * scale) @ v
import numpy as np
exec(open('layer_bisect.py').read().split('if __name__')[0])
def bf(name):
    u=np.fromfile(name,dtype='<u2').reshape(-1).astype('<u4'); return (u << np.uint32(16)).view('<f4')
def cos(a,b):
    a=np.asarray(a,np.float64).ravel(); b=np.asarray(b,np.float64).ravel()
    return float(np.dot(a,b)/max(np.linalg.norm(a)*np.linalg.norm(b),1e-30))
def softmax(x):
    e = np.exp(x - x.max())
    return e/e.sum()

# decode 层: compact layer 0 = real layer 3 (24 q heads, 4 kv heads)
Hq, Hkv, D = 24, 4, 256
qn = bf('attn_qn_dec.bin').reshape(Hq, D).astype(np.float64)   # rope(pos1)
kn_cache = bf('attn_kn_pre.bin').reshape(Hkv, D).astype(np.float64)  # prefill kn (rope pos0)
v_cache  = bf('attn_v_pre.bin').reshape(Hkv, D).astype(np.float64)   # prefill v
a_eng = bf('attn_a_raw_dec.bin').reshape(Hq, D).astype(np.float64)
scale = 1.0/np.sqrt(D)

# MQA: 24 q heads -> 4 kv heads, 每 6 个 q 共享 1 个 kv
a = np.zeros((Hq, D), np.float64)
for qh in range(Hq):
    kh = qh // (Hq // Hkv)
    # cache 只有 pos0 (prefill); decode 自身 pos1 是 causal 遮住的 (valid_columns=1)
    score = qn[qh] @ kn_cache[kh] * scale
    w = softmax(np.array([score]))  # 只有 1 个 key
    a[qh] = w[0] * v_cache[kh]
print('decode attention a vs engine: cos=%.8f' % cos(a, a_eng))
print('engine a norm=%.3f cpu a norm=%.3f' % (np.linalg.norm(a_eng), np.linalg.norm(a)))
for qh in [0,1,6,12,23]:
    print('  qh=%d cos=%.8f' % (qh, cos(a[qh], a_eng[qh])))