# decode s1 GDN conv 链 CPU 验证: h -> qkv投影 -> conv(+state_in) -> silu -> q/k/v
# 输入: gdn_h_0_s1 (h, pre-norm 投影输入? 看 dump 语义)
#       conv_state_in_0_s1 [10240,3] (decode 起点状态)
# 权重: text/layers/0/gdn/query/key/value [2048,5120]/[2048,5120]/[6144,5120]
#       conv [4,10240]
# 对比: gdn_q_0_s1 / gdn_k_0_s1 / gdn_v_0_s1 (conv 输出)
import numpy as np, os, glob
exec(open('layer_bisect.py').read().split('if __name__')[0])
silu = lambda x: x/(1+np.exp(-x))
def cos(a,b):
    a=np.asarray(a,np.float64).ravel(); b=np.asarray(b,np.float64).ravel()
    return float(np.dot(a,b)/max(np.linalg.norm(a)*np.linalg.norm(b),1e-30))
def bf16(n):
    u = np.fromfile(n, dtype='<u2').astype('<u4')
    return (u << np.uint32(16)).view('<f4')
def deqmat(bk, rows):
    off, sh, fmt = obj_of(bk); bpb = BB[fmt]; deqfn = DEQF[fmt]
    nblk = sh[1]//256; rb = nblk*bpb
    M = np.zeros((rows, sh[1]), np.float32)
    for r in range(rows):
        base = HDR + off + r*rb
        M[r] = np.concatenate([deqfn(data[base+bb*bpb:base+(bb+1)*bpb]) for bb in range(nblk)])
    return M

gidx = 0; step = 1
h = bf16('gdn_h_%d_s%d.bin' % (gidx, step)).reshape(-1, 5120)   # [1,5120]?
print('h shape:', h.shape, 'norm=%.4f' % np.linalg.norm(h))
st = bf16('conv_state_in_%d_s%d.bin' % (gidx, step)).reshape(10240, 3)  # [10240,3]
print('conv_state shape:', st.shape)

qW = deqmat('text/layers/0/gdn/query', 2048)
kW = deqmat('text/layers/0/gdn/key', 2048)
vW = deqmat('text/layers/0/gdn/value', 6144)
# qkv 投影: [1,5120] @ W.T -> [1,2048]
q = h.astype(np.float32) @ qW.T
k = h.astype(np.float32) @ kW.T
v = h.astype(np.float32) @ vW.T
print('投影后 q norm=%.2f k norm=%.2f v norm=%.2f' % (np.linalg.norm(q), np.linalg.norm(k), np.linalg.norm(v)))
proj = np.concatenate([q, k, v], axis=1)  # [1,10240]

# conv: state_in 3列 + 新 proj 1列, 权重 4 taps
conv_off, conv_sh, _ = obj_of('text/layers/0/gdn/convolution')
cu = np.frombuffer(data[HDR+conv_off:HDR+conv_off+conv_sh[0]*conv_sh[1]*2], dtype='<u2').astype('<u4')
Wc = (cu << np.uint32(16)).view('<f4').reshape(conv_sh)  # [4,10240]
out = (st[:,0]*Wc[0] + st[:,1]*Wc[1] + st[:,2]*Wc[2] + proj[0]*Wc[3])  # [10240]
out_silu = silu(out)
q_cpu, k_cpu, v_cpu = out_silu[:2048], out_silu[2048:4096], out_silu[4096:]
q_eng = bf16('gdn_q_%d_s%d.bin' % (gidx, step)).reshape(-1)
k_eng = bf16('gdn_k_%d_s%d.bin' % (gidx, step)).reshape(-1)
v_eng = bf16('gdn_v_%d_s%d.bin' % (gidx, step)).reshape(-1)
print('conv 输出: q cos=%.8f (cpu %.2f eng %.2f)  k cos=%.8f  v cos=%.8f' % (
    cos(q_cpu, q_eng), np.linalg.norm(q_cpu), np.linalg.norm(q_eng),
    cos(k_cpu, k_eng), cos(v_cpu, v_eng)))
