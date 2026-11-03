# layer37 (gidx=28) decode step1 全链逐项对比：定位深层 GDN cos 0.99 差异
# dump: q/k/v/z (bf16), h (bf16), g/beta (f32), state_in (f32), o/on (bf16)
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
q_eng = bf16(f'gdn_q_{gidx}_s1.bin').astype(np.float64)   # [2048]
k_eng = bf16(f'gdn_k_{gidx}_s1.bin').astype(np.float64)
v_eng = bf16(f'gdn_v_{gidx}_s1.bin').astype(np.float64)
z_eng = bf16(f'gdn_z_{gidx}_s1.bin').astype(np.float64)
h_eng = bf16(f'gdn_h_{gidx}_s1.bin').astype(np.float64)
g_eng = np.fromfile(f'gdn_g_{gidx}_s1.bin', dtype='<f4')
beta_eng = np.fromfile(f'gdn_beta_{gidx}_s1.bin', dtype='<f4')
state_eng = np.fromfile(f'gdn_state_in_{gidx}_s1.bin', dtype='<f4').reshape(48,128,128).astype(np.float64)  # [48][128dv][128dk]
o_eng = bf16(f'gdn_o_{gidx}_s1.bin').astype(np.float64)
on_eng = bf16(f'gdn_on_{gidx}_s1.bin').astype(np.float64)
print('== layer37 decode step1 intermediates ==')
print('h cos check: |h_eng| =', np.linalg.norm(h_eng))

# CPU: 输入 x = decode 的 gdn-in（没有 decode 的 gdn-in dump! 用 gdn_h 反推?）
# h 是 rmsnorm(x) 输出，x 是 gdn-in。但 verify 输入 = 上一 mlp 输出。
# 直接反推: x = h / (inv*(inw+1))? 不行。用状态链的 q/k 反推不可靠。
# 更好: 直接对比 q/k/v/z 与 CPU（用 h_eng 作为 rmsnorm 输出）
# CPU rmsnorm: h = x * inv * (inw+1), 所以 x = h / (inv*(inw+1))
in_off,_,_ = obj_of(f'text/layers/{layer}/input_norm'); inw = read_bf16_obj(in_off, 5120)
inv = 1.0/np.sqrt(np.mean((h_eng/(inw+1.0))**2) + 1e-6)
x_rec = (h_eng / ((inw+1.0) * inv)).astype(np.float64)  # 反推的输入
print('reconstructed x norm:', np.linalg.norm(x_rec))

# CPU q/k/v/z 投影
def proj(bk, rows):
    off, sh, fmt = obj_of(bk)
    return matmul_quant(off, rows, 5120, fmt, x_rec.astype(np.float32))
q_cpu = proj(f'text/layers/{layer}/gdn/query', 2048).astype(np.float64)
k_cpu = proj(f'text/layers/{layer}/gdn/key', 2048).astype(np.float64)
v_cpu = proj(f'text/layers/{layer}/gdn/value', 6144).astype(np.float64)
z_cpu = proj(f'text/layers/{layer}/gdn/z', 6144).astype(np.float64)
print('q cos:', cos(q_cpu, q_eng), ' k cos:', cos(k_cpu, k_eng))
print('v cos:', cos(v_cpu, v_eng), ' z cos:', cos(z_cpu, z_eng))

# conv: T=1 state=0? decode 的 conv state 非0! (prefill 后 history)
# 所以 decode 的 conv 输出 = silu(Wc[0]*h[-3]+Wc[1]*h[-2]+Wc[2]*h[-1]+Wc[3]*h)
# CPU 需要 decode 步的 conv history。但引擎 gdn_q 是 conv 后! 对比 q_cpu(无conv) vs q_eng(有conv) 应不同。
# 关键：h_eng 是 rmsnorm 输出，q_eng 是 conv 后输出。直接对比 q 需要 conv history。
# 改为对比 state 演化：state_eng vs CPU 用 (q_eng,k_eng,v_eng,g_eng,beta_eng) 复算
Dd, Hq, Hv = 128, 16, 48
qm = q_eng.reshape(Hq, Dd); km = k_eng.reshape(Hq, Dd); vm = v_eng.reshape(Hv, Dd)
def l2norm(xm): return xm/np.sqrt((xm*xm).sum(axis=-1, keepdims=True)+1e-6)
kn = l2norm(km); qn = l2norm(qm)
scale = 1.0/np.sqrt(Dd)
# CPU scan: 完整更新公式（与 decode_scan_on 一致），o 用更新后 state 计算
o_cpu = np.zeros((Hv, Dd), np.float64)
for vh in range(Hv):
    qh = vh//(Hv//Hq)
    alpha = float(np.exp(g_eng[vh])); bv = float(beta_eng[vh])
    partial = state_eng[vh] @ kn[qh]
    delta = bv * (vm[vh] - alpha * partial)
    o_cpu[vh] = (alpha*state_eng[vh] + np.outer(delta, kn[qh])) @ qn[qh] * scale
print('scan o (updated state): cos =', cos(o_cpu, o_eng))

# gated_rmsnorm + silu(z)
n_off,_,_ = obj_of(f'text/layers/{layer}/gdn/norm'); normw = read_bf16_obj(n_off, Dd)
inv2 = 1.0/np.sqrt(np.mean(o_cpu.astype(np.float32)**2, axis=1, keepdims=True)+1e-6)
zm = z_eng.reshape(Hv, Dd)
on_cpu = (o_cpu*inv2*normw[None,:]*silu(zm)).astype(np.float32).ravel()
print('on cos:', cos(on_cpu, on_eng))