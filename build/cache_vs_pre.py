# 验证 decode 读到的 cache K == prefill 写入的 attn_kn_pre (rope 后 kn, head0 tokens 0..1).
# attn_kn_pre.bin: [256, 4, 133] bf16, ne = [d, kv_head, token].
# cache_k_p0.bin: decode 第1步后 page0 head0 tokens 0..1 的 bf16 K (d 连续, 64 tokens/page).
# 布局: cache[token][d] 连续, head0 page0: tokens 0..63, d 连续 -> 前 512 bf16 = token0-1 的 d=0..255.
import numpy as np, struct

def bf(name, n=None):
    u = np.fromfile(name, dtype='<u2')
    if n is not None: u = u[:n]
    return (u.astype('<u4') << np.uint32(16)).view('<f4')

def cos(a, b):
    a = np.asarray(a, np.float64).ravel(); b = np.asarray(b, np.float64).ravel()
    return float(np.dot(a, b) / max(np.sqrt(np.dot(a, a)) * np.sqrt(np.dot(b, b)), 1e-30))

kn_pre = bf('attn_kn_pre.bin')              # [256*4*133]
kn0 = kn_pre.reshape(256, 4, 133)           # [d, head, token]
# head0 tokens 0,1
pre_t0 = kn0[:, 0, 0]
pre_t1 = kn0[:, 0, 1]
# cache page0: token-major, [token][d] d 连续
cache = bf('cache_k_p0.bin', 512).reshape(2, 256)
print('== cache[token=0][d] vs prefill kn[head0, token0] ==')
print('cos =', cos(cache[0], pre_t0))
print('cache[0,:8] =', np.round(cache[0,:8], 5))
print('pre t0 [:8]  =', np.round(pre_t0[:8], 5))
print('== cache[token=1][d] vs prefill kn[head0, token1] ==')
print('cos =', cos(cache[1], pre_t1))
print('cache[1,:8] =', np.round(cache[1,:8], 5))
print('pre t1 [:8]  =', np.round(pre_t1[:8], 5))
print('|cache0|', np.linalg.norm(cache[0]), '|pre0|', np.linalg.norm(pre_t0))
