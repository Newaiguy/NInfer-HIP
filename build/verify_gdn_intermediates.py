# 深层 GDN prefill 中间量对比（layer37, gidx=28, token0）
# 引擎 dump 的 gdn_q/k/v/z/g/beta 是 prefill 的（_s0）
# CPU 参考逐项对比，定位 cos 0.99 差异点
import numpy as np, struct, os
os.chdir('D:/ninfer-hip-migrate/build')
exec(open('layer_bisect.py').read().split('if __name__')[0])
silu = lambda x: x/(1+np.exp(-x))
def bf16(name):
    u = np.fromfile(name, dtype='<u2').reshape(-1).astype('<u4')
    return (u << np.uint32(16)).view('<f4')
def cos(a, b):
    a = np.asarray(a, np.float64).ravel(); b = np.asarray(b, np.float64).ravel()
    return float(np.dot(a, b)/max(np.linalg.norm(a)*np.linalg.norm(b), 1e-30))

layer = 37; gidx = 28
# 引擎 prefill dump（T=112）
q_eng = bf16(f'gdn_q_{gidx}_s0.bin').reshape(112, 2048).astype(np.float64)
k_eng = bf16(f'gdn_k_{gidx}_s0.bin').reshape(112, 2048).astype(np.float64)
v_eng = bf16(f'gdn_v_{gidx}_s0.bin').reshape(112, 6144).astype(np.float64)
z_eng = bf16(f'gdn_z_{gidx}_s0.bin').reshape(112, 6144).astype(np.float64)
g_eng = np.fromfile(f'gdn_g_{gidx}_s0.bin', dtype='<f4').reshape(112, 48)
beta_eng = np.fromfile(f'gdn_beta_{gidx}_s0.bin', dtype='<f4').reshape(112, 48)
h_eng = bf16(f'gdn_h_{gidx}_s0.bin').reshape(112, 5120).astype(np.float64)
print('engine dumps loaded:', q_eng.shape, g_eng.shape)

# CPU 参考：输入 x = gdn-in[gidx]
d, t, p = RECS[('gdn-in', gidx)]
u = np.frombuffer(D[p:p+d*t*2], dtype='<u2').astype('<u4')
x = (u << np.uint32(16)).view('<f4').reshape(t, d).astype(np.float64)  # [112, 5120]
# CPU rmsnorm -> h
in_off,_,_ = obj_of(f'text/layers/{layer}/input_norm'); inw = read_bf16_obj(in_off, 5120)
inv = 1.0/np.sqrt(np.mean(x**2, axis=1, keepdims=True) + 1e-6)
h_cpu = (x * inv * (inw + 1.0)).astype(np.float32)
print('h_cpu vs eng h: cos =', cos(h_cpu, h_eng))

# CPU q/k/v/z 投影（用引擎相同输入 x 的 rmsnorm h）
def proj(bk, rows):
    off, sh, fmt = obj_of(bk)
    # matmul_quant 是 T=1 的；对 T=112 需要 loop
    outs = np.zeros((112, rows), np.float32)
    for tok in range(112):
        outs[tok] = matmul_quant(off, rows, 5120, fmt, h_cpu[tok])
    return outs
q_cpu = proj(f'text/layers/{layer}/gdn/query', 2048)
k_cpu = proj(f'text/layers/{layer}/gdn/key', 2048)
v_cpu = proj(f'text/layers/{layer}/gdn/value', 6144)
z_cpu = proj(f'text/layers/{layer}/gdn/z', 6144)
print('q cos:', cos(q_cpu, q_eng))
print('k cos:', cos(k_cpu, k_eng))
print('v cos:', cos(v_cpu, v_eng))
print('z cos:', cos(z_cpu, z_eng))