"""Decode step-0 attention full CPU replay, correct [head][dim] layout.

Cache at decode step 0:
  row 0: prefill K/V (1 token, pos=0, post-rope == pre-rope since rot(0)=identity)
  row 1: decode appended K/V (pos=1, post-rope)
Query: decode qn post-rope (pos=1).
Compare against engine attn_a_raw_dec_s0.bin.
"""
import numpy as np


def bf(n):
    u = np.frombuffer(open(n, 'rb').read(), dtype='<u2').astype('<u4')
    return (u << np.uint32(16)).view('<f4')


# kTextRopeInvFrequency for theta=1e7, rotary_dim=64
FREQ = np.array([
    1.000000000e+00, 6.042963902e-01, 3.651741273e-01, 2.206734069e-01, 1.333521432e-01,
    8.058421878e-02, 4.869675252e-02, 2.942727176e-02, 1.778279410e-02, 1.074607828e-02,
    6.493816316e-03, 3.924189758e-03, 2.371373706e-03, 1.433012570e-03, 8.659643234e-04,
    5.232991147e-04, 3.162277660e-04, 1.910952975e-04, 1.154781985e-04, 6.978305849e-05,
    4.216965034e-05, 2.548296748e-05, 1.539926526e-05, 9.305720409e-06, 5.623413252e-06,
    3.398208329e-06, 2.053525026e-06, 1.240937761e-06, 7.498942093e-07, 4.531583638e-07,
    2.738419634e-07, 1.654817100e-07], dtype=np.float64)


def rope(x, pos):
    """Apply Text1D RoPE to [head][dim] x, rotary_dim=64: dim i <-> dim i+32."""
    x = x.astype(np.float64).copy()
    for i in range(32):
        ang = pos * FREQ[i]
        c, s = np.cos(ang), np.sin(ang)
        a = x[:, i].copy()
        b = x[:, i + 32].copy()
        x[:, i] = a * c - b * s
        x[:, i + 32] = b * c + a * s
    return x


def cos(a, b):
    return float(np.dot(a.ravel(), b.ravel()) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30))


# --- load engine dumps ---
# prefill: 1 token (ids_hello), post-rope kn (pos 0 -> identity), v
k_pre = bf('attn_kn_pre.bin').reshape(4, 256)      # [kv_head][dim], post-rope
v_pre = bf('attn_v_pre.bin').reshape(4, 256)       # [kv_head][dim], no rope
assert np.allclose(k_pre, rope(k_pre, 0), atol=1e-4), "prefill kn should be rot-identity"

# decode: post-rope qn/kn, raw v, engine attention out
q_dec = bf('attn_qn_dec_s0.bin').reshape(24, 256)  # [q_head][dim], post-rope
k_dec = bf('attn_kn_dec_s0.bin').reshape(4, 256)   # [kv_head][dim], post-rope
v_dec = bf('attn_v_dec_s0.bin').reshape(4, 256)    # [kv_head][dim], no rope
a_eng = bf('attn_a_raw_dec_s0.bin').reshape(24, 256)

# sanity: engine post-rope decode kn vs CPU rope of its pre-rope twin
k_norope = bf('attn_kn_norope_pre.bin')  # prefill kn pre-rope? no - this is pref's before-rope
print('k_pre norm', np.linalg.norm(k_pre), 'k_dec norm', np.linalg.norm(k_dec))
print('v_pre norm', np.linalg.norm(v_pre), 'v_dec norm', np.linalg.norm(v_dec))

# --- GQA attention: 24 q heads, 4 kv heads, 6 q per kv (qh = kvh*6 + q) ---
head_dim = 256
scale = 1.0 / np.sqrt(head_dim)
cache_len = 2  # prefill row + decode row

K = np.stack([k_pre, k_dec], axis=0)   # [pos][kv_head][dim]
V = np.stack([v_pre, v_dec], axis=0)   # [pos][kv_head][dim]

out = np.zeros((24, 256), dtype=np.float64)
for qh in range(24):
    kvh = qh // 6
    q = q_dec[qh]                       # [dim]
    # scores over cache positions: [pos]
    scores = np.array([np.dot(K[pos, kvh, :], q) for pos in range(cache_len)]) * scale
    # causal: row 1 (decode) attends to both; row 0 (prefill) attends only itself, but
    # decode only queries once -> no mask needed beyond what positions imply
    p = np.exp(scores - scores.max())
    p = p / p.sum()
    out[qh] = np.array([np.dot(V[pos, kvh, :], p[pos]) for pos in range(cache_len)]).sum(axis=0)

c = cos(out, a_eng)
print(f'decode attn CPU vs engine: cos={c:.6f}')
print('cpu out[0,:6]', np.round(out[0, :6], 4))
print('eng out[0,:6]', np.round(a_eng[0, :6], 4))
print('norms cpu=%.4f eng=%.4f' % (np.linalg.norm(out), np.linalg.norm(a_eng)))