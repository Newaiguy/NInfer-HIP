# 1-token prefill GDN layer0: CPU 复现 rmsnorm->qkv投影->conv, 对比引擎 conv 后 q/k/v
# 引擎: h=gdn_pf_h_0_early.bin (rmsnorm 后?) 实际是 rmsnorm 前? 用 engines 的 inw 推测
# 简化: 引擎给出 q/k/v(conv 后) = gdn_q/k/v_pf.bin. CPU 从 h 投影到 qkv_h, conv 后对比
import numpy as np, os
os.chdir('D:/ninfer-hip-migrate/build')
exec(open('layer_bisect.py').read().split('if __name__')[0])
silu = lambda x: x / (1 + np.exp(-x))
def cos(a, b):
    a = np.asarray(a, np.float64).ravel(); b = np.asarray(b, np.float64).ravel()
    return float(np.dot(a, b) / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-30))
def bf16_file(n, shp):
    u = np.frombuffer(open(n, 'rb').read(), dtype='<u2').astype('<u4')
    return (u << np.uint32(16)).view('<f4').reshape(*shp)
def deqmat(bk, rows):
    off, sh, fmt = obj_of(bk); bpb = BB[fmt]; deqfn = DEQF[fmt]
    nblk = sh[1] // 256; rb = nblk * bpb
    M = np.zeros((rows, sh[1]), np.float32)
    for r in range(rows):
        base = HDR + off + r * rb
        M[r] = np.concatenate([deqfn(data[base + bb * bpb:base + (bb + 1) * bpb]) for bb in range(nblk)])
    return M

real = 0
# 引擎 dump
h_eng = bf16_file('gdn_pf_h_0_early.bin', (1, 5120)).astype(np.float64)
q_eng = bf16_file('gdn_q_pf.bin', (1, 2048)).astype(np.float64)
k_eng = bf16_file('gdn_k_pf.bin', (1, 2048)).astype(np.float64)
v_eng = bf16_file('gdn_v_pf.bin', (1, 6144)).astype(np.float64)
print('h eng norm=%.3f' % np.linalg.norm(h_eng))

# rmsnorm: h 已经是 rmsnorm 后? gdn_pf_h_0_early 注释说 early=投影前. 尝试两条: 直接投影 / rmsnorm 后投影
in_off, _, _ = obj_of('text/layers/%d/input_norm' % real)
inw = read_bf16_obj(in_off, 5120).astype(np.float64)
inv = 1.0 / np.sqrt(np.mean(h_eng ** 2, axis=1, keepdims=True) + 1e-6)
h_norm = h_eng * inv * (1.0 + inw)[None, :]
print('h after rmsnorm norm=%.3f' % np.linalg.norm(h_norm))

# 投影 (pre-conv): 这里查 query/key/value 权重
qW = deqmat('text/layers/%d/gdn/query' % real, 2048)
kW = deqmat('text/layers/%d/gdn/key' % real, 2048)
vW = deqmat('text/layers/%d/gdn/value' % real, 6144)
q_h = (h_norm @ qW.T).astype(np.float64)
k_h = (h_norm @ kW.T).astype(np.float64)
v_h = (h_norm @ vW.T).astype(np.float64)
print('投影后 (conv前): q=%.3f k=%.3f v=%.3f' % (np.linalg.norm(q_h), np.linalg.norm(k_h), np.linalg.norm(v_h)))
print('引擎 conv后:      q=%.3f k=%.3f v=%.3f' % (np.linalg.norm(q_eng), np.linalg.norm(k_eng), np.linalg.norm(v_eng)))
print('q 投影 vs 引擎: cos=%.6f' % cos(q_h, q_eng))
print('v 投影 vs 引擎: cos=%.6f' % cos(v_h, v_eng))