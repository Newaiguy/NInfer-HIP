# layer37 prefill GDN 完整 CPU 复算（112 token）vs 引擎 gdn[37] dump
# 关键：验证 prefill 的 conv + scan（chunked 路径）
import numpy as np, struct, os, time
os.chdir('D:/ninfer-hip-migrate/build')
exec(open('layer_bisect.py').read().split('if __name__')[0])
silu = lambda x: x/(1+np.exp(-x))

def get0(tag, l):
    d, t, p = RECS[(tag, l)]
    u = np.frombuffer(D[p:p+d*t*2], dtype='<u2').astype('<u4')
    return (u << np.uint32(16)).view('<f4').reshape(d, t).T  # [T, dim]

# 向量化反量化整个权重矩阵 [rows, k] -> float32
def dequant_matrix(off, rows, k, fmt):
    bpb = BB[fmt]; deqfn = DEQF[fmt]
    nblk = k // 256; rb = nblk * bpb
    M = np.zeros((rows, k), np.float32)
    for r in range(rows):
        base = HDR + off + r*rb
        cols = [deqfn(data[base+bb*bpb : base+(bb+1)*bpb]) for bb in range(nblk)]
        M[r] = np.concatenate(cols)
    return M

layer = 37; gidx = 28
x = get0('gdn-in', gidx).astype(np.float32)  # [112, 5120] 引擎 prefill 输入
eng_gdn = get0('gdn', layer).astype(np.float32)  # [112, 5120] 引擎 GDN 输出
print('inputs:', x.shape, eng_gdn.shape, '|gdn-in| =', np.linalg.norm(x[0]))

# 1) rmsnorm -> h [112, 5120]
in_off,_,_ = obj_of(f'text/layers/{layer}/input_norm'); inw = read_bf16_obj(in_off, 5120)
inv = (1.0/np.sqrt(np.mean(x.astype(np.float64)**2, axis=1, keepdims=True)+1e-6)).astype(np.float32)  # [T,1]
h = (x.astype(np.float32)*inv*(inw+1.0)).astype(np.float32)

# 2) q/k/v/z 投影 (一次性反量化)
t0=time.time()
def dw(bk, rows):
    off, sh, fmt = obj_of(bk)
    return dequant_matrix(off, rows, sh[1], fmt)
qW = dw(f'text/layers/{layer}/gdn/query', 2048)
kW = dw(f'text/layers/{layer}/gdn/key', 2048)
vW = dw(f'text/layers/{layer}/gdn/value', 6144)
zW = dw(f'text/layers/{layer}/gdn/z', 6144)
print(f'dequant matrices done {time.time()-t0:.0f}s')
q = h @ qW.T   # [112, 2048]
k = h @ kW.T
v = h @ vW.T
z = h @ zW.T

# 3) conv 1d: 4-tap 因果卷积, 10240 通道, 初始 state 0
conv_off,conv_sh,_ = obj_of(f'text/layers/{layer}/gdn/convolution')
taps, ch = conv_sh[0], conv_sh[1]
cu = np.frombuffer(data[HDR+conv_off:HDR+conv_off+taps*ch*2], dtype='<u2').astype('<u4')
Wc = (cu << np.uint32(16)).view('<f4').reshape(taps, ch)  # [4, 10240]
qkv = np.concatenate([q, k, v], axis=1)  # [112, 10240]
# conv: y[t][c] = sum_{i=0}^{3} Wc[i][c] * qkv[t-3+i][c]  (state 0 起始, causal)
qkv_pad = np.zeros((16+3, ch), np.float32)
qkv_pad[3:] = qkv
conv_out = np.zeros((16, ch), np.float32)
for i in range(4):
    conv_out += Wc[i][None, :] * qkv_pad[i:i+16]
qkv_c = silu(conv_out)  # [112, 10240]
qc, kc, vc = qkv_c[:, :2048], qkv_c[:, 2048:4096], qkv_c[:, 4096:]
print('conv done')

# 4) scan: 每 token 更新 state, 输出 o
Dd, Hq, Hv = 128, 16, 48
scale = 1.0/np.sqrt(Dd)
def l2norm(xm): return xm/np.sqrt((xm*xm).sum(axis=-1, keepdims=True)+1e-6)
# g/beta
ap_off,_,_ = obj_of(f'text/layers/{layer}/gdn/a_projection'); Wa = read_bf16_obj(ap_off, 48*5120).reshape(48,5120)
bp_off,_,_ = obj_of(f'text/layers/{layer}/gdn/b_projection'); Wb = read_bf16_obj(bp_off, 48*5120).reshape(48,5120)
a_off,_,_ = obj_of(f'text/layers/{layer}/gdn/a_log'); alog = read_f32_obj(a_off, 48)
d_off,_,_ = obj_of(f'text/layers/{layer}/gdn/dt_bias'); dtb = read_f32_obj(d_off, 48)
def softplus(v): return np.log1p(np.exp(-np.abs(v))) + np.maximum(v, 0)
x_gated = x.astype(np.float64) * (inw.astype(np.float64)+1.0)
g_all = -np.exp(alog) * softplus((Wa @ x_gated.T).T * inv + dtb)   # [16, 48]
beta_all = 1.0/(1.0+np.exp(-(Wb @ x_gated.T).T * inv))

qm = qc.reshape(16, Hq, Dd); km = kc.reshape(16, Hq, Dd); vm = vc.reshape(16, Hv, Dd)
kn = l2norm(km); qn = l2norm(qm)
o = np.zeros((16, Hv, Dd), np.float32)
state = np.zeros((Hv, Dd, Dd), np.float64)
for t in range(16):
    for vh in range(Hv):
        qh = vh//(Hv//Hq)
        alpha = float(np.exp(g_all[t, vh])); bv = float(beta_all[t, vh])
        partial = state[vh] @ kn[t, qh]
        delta = bv * (vm[t, vh] - alpha * partial)
        state[vh] = alpha*state[vh] + np.outer(delta, kn[t, qh])
        o[t, vh] = (state[vh] @ qn[t, qh]).astype(np.float32) * scale
print('scan done')

# 5) gated_rmsnorm + o_proj
n_off,_,_ = obj_of(f'text/layers/{layer}/gdn/norm'); normw = read_bf16_obj(n_off, Dd)
inv2 = 1.0/np.sqrt(np.mean(o.astype(np.float64)**2, axis=2, keepdims=True)+1e-6)
zm = z.reshape(16, Hv, Dd)
on = (o.astype(np.float64)*inv2*normw[None,None,:]*silu(zm).astype(np.float64)).astype(np.float32)  # [16,48,128]
on_flat = on.reshape(16, 6144)
out_off, out_sh, out_fmt = obj_of(f'text/layers/{layer}/gdn/output')
outW = dequant_matrix(out_off, out_sh[0], out_sh[1], out_fmt)  # [5120, 6144]
delta = on_flat @ outW.T  # [16, 5120]
result = x + delta
c = np.dot(result.ravel(), eng_gdn.ravel()) / (np.linalg.norm(result)*np.linalg.norm(eng_gdn))
print('layer37 prefill GDN: cos=%.8f' % c)
print('  |cpu|=%.3f |eng|=%.3f' % (np.linalg.norm(result), np.linalg.norm(eng_gdn)))
for tok in [0, 7, 15]:
    cc = np.dot(result[tok], eng_gdn[tok])/(np.linalg.norm(result[tok])*np.linalg.norm(eng_gdn[tok]))
    print('  tok%d cos=%.8f' % (tok, cc))