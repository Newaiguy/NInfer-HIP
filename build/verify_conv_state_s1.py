# 验证 decode s1 conv_state_in == prefill 末 3 token 的 projected qkv
# prefill h: gdn_pf_h_0_early.bin [68,5120] (norm 后, 预投影)
# conv_state_in_0_s1: [10240,3] = [S65, S66, S67]?
import numpy as np, os
exec(open('layer_bisect.py').read().split('if __name__')[0])
def bf16(n, shp=None):
    u = np.fromfile(n, dtype='<u2').astype('<u4')
    f = (u << np.uint32(16)).view('<f4')
    return f.reshape(*shp) if shp else f
def cos(a,b):
    a=np.asarray(a,np.float64).ravel(); b=np.asarray(b,np.float64).ravel()
    return float(np.dot(a,b)/max(np.linalg.norm(a)*np.linalg.norm(b),1e-30))
def deqmat(bk, rows):
    off, sh, fmt = obj_of(bk); bpb = BB[fmt]; deqfn = DEQF[fmt]
    nblk = sh[1]//256; rb = nblk*bpb
    M = np.zeros((rows, sh[1]), np.float32)
    for r in range(rows):
        base = HDR + off + r*rb
        M[r] = np.concatenate([deqfn(data[base+bb*bpb:base+(bb+1)*bpb]) for bb in range(nblk)])
    return M

h_pf = bf16('gdn_pf_h_0_early.bin', (68, 5120)).astype(np.float32)
print('prefill h: [68,5120] |h66|=%.3f |h67|=%.3f' % (np.linalg.norm(h_pf[66]), np.linalg.norm(h_pf[67])))

qW = deqmat('text/layers/0/gdn/query', 2048)
kW = deqmat('text/layers/0/gdn/key', 2048)
vW = deqmat('text/layers/0/gdn/value', 6144)
def proj(h_row):
    q = h_row @ qW.T; k = h_row @ kW.T; v = h_row @ vW.T
    return np.concatenate([q, k, v])  # [10240]

st = bf16('conv_state_in_0_s1.bin', (10240, 3))
print('conv_state_in_0_s1: cols norm=%.3f %.3f %.3f' % (np.linalg.norm(st[:,0]), np.linalg.norm(st[:,1]), np.linalg.norm(st[:,2])))
for idx, name in [(65,'S65'), (66,'S66'), (67,'S67')]:
    s = proj(h_pf[idx])
    print('  col0 vs %s = %.6f | col1 vs %s = %.6f | col2 vs %s = %.6f' % (
        name, cos(st[:,0], s), name, cos(st[:,1], s), name, cos(st[:,2], s)))

# 另外: gdn_q_pf 末 token 是 conv 后, 与 conv_state_in 无直接关系, 但可对照 prefill 末 2 token conv 值
# 重要: 用 st + decode h 重算 conv, 与引擎 gdn_q_0_s1 对比
h_d = bf16('gdn_h_0_s1.bin', (1, 5120)).astype(np.float32)
p_new = proj(h_d[0])
conv_off, conv_sh, _ = obj_of('text/layers/0/gdn/convolution')
cu = np.frombuffer(data[HDR+conv_off:HDR+conv_off+conv_sh[0]*conv_sh[1]*2], dtype='<u2').astype('<u4')
Wc = (cu << np.uint32(16)).view('<f4').reshape(conv_sh)
silu = lambda x: x/(1+np.exp(-x))
out = silu(st[:,0]*Wc[0] + st[:,1]*Wc[1] + st[:,2]*Wc[2] + p_new*Wc[3])
q_cpu, k_cpu, v_cpu = out[:2048], out[2048:4096], out[4096:]
q_eng = bf16('gdn_q_0_s1.bin')
k_eng = bf16('gdn_k_0_s1.bin')
v_eng = bf16('gdn_v_0_s1.bin')
print('decode s1 conv: q cos=%.6f (cpu %.3f eng %.3f)  k cos=%.6f  v cos=%.6f' % (
    cos(q_cpu, q_eng), np.linalg.norm(q_cpu), np.linalg.norm(q_eng), cos(k_cpu, k_eng), cos(v_cpu, v_eng)))