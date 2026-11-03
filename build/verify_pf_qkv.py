# 终极分割：layer37 prefill 的 q/k/v/h CPU 复算 vs 引擎 dump（同 run 13:22）
import numpy as np, struct, os, time
os.chdir('D:/ninfer-hip-migrate/build')
exec(open('layer_bisect.py').read().split('if __name__')[0])
silu = lambda x: x/(1+np.exp(-x))
def cos(a,b):
    a=np.asarray(a,np.float64).ravel(); b=np.asarray(b,np.float64).ravel()
    return float(np.dot(a,b)/max(np.linalg.norm(a)*np.linalg.norm(b),1e-30))
def bf16(name):
    u=np.fromfile(name,dtype='<u2').astype('<u4')
    return (u<<np.uint32(16)).view('<f4')
layer=37; gidx=28

# 引擎 prefill dump（同 run）
h_eng = bf16('gdn_pf_h_28.bin').reshape(112,5120).astype(np.float32)  # 布局试 [T,dim]
q_eng = bf16('gdn_pf_q_28.bin')
k_eng = bf16('gdn_pf_k_28.bin')
v_eng = bf16('gdn_pf_v_28.bin')
print('h shape guess (112,5120):', h_eng.shape, '|h0|=', np.linalg.norm(h_eng[0]))
print('q len:', len(q_eng), 'k len:', len(k_eng), 'v len:', len(v_eng))
# q/k/v 布局 [T, 2048] 或 [2048, T]
for qname, qe, dim in [('q', q_eng, 2048), ('k', k_eng, 2048), ('v', v_eng, 6144)]:
    print(f'  {qname}: try (112,{dim}): |row0|={np.linalg.norm(qe.reshape(112,dim)[0]):.3f}  try ({dim},112): |col0|={np.linalg.norm(qe.reshape(dim,112)[:,0]):.3f}')

# CPU rmsnorm: h = rmsnorm(x) = x*inv*(w+1); 用引擎 h 反推 x 再投影? 
# 直接用 x 验证: x = 引擎 gdn-in?此 run 无 DUMP_LAYERS。但 h_eng 是 rmsnorm 后!
# 要算 q/k/v 需要原始 x (gdn-in)。rmsnorm 是逐行可逆的: x = h / (inv*(w+1)), inv = 1/sqrt(mean(x^2)+eps)
# 迭代解 x
in_off,_,_ = obj_of(f'text/layers/{layer}/input_norm'); inw = read_bf16_obj(in_off, 5120)
h0 = h_eng[0]
y0 = h0 / (inw + 1.0)   # = x0 * inv0
s = 1.0
for _ in range(80):
    xr = y0 * s
    s = float(np.sqrt(np.mean(xr.astype(np.float64)**2) + 1e-6))
x0 = y0 * s
print('recon x0 |x|=%.3f' % np.linalg.norm(x0))

# CPU q/k/v 投影 (iq3_s 权重)
def dw(bk, rows):
    off,sh,fmt = obj_of(bk)
    bpb=BB[fmt]; deqfn=DEQF[fmt]; nblk=sh[1]//256; rb=nblk*bpb
    M=np.zeros((rows,sh[1]),np.float32)
    for r in range(rows):
        base=HDR+off+r*rb
        M[r]=np.concatenate([deqfn(data[base+bb*bpb:base+(bb+1)*bpb]) for bb in range(nblk)])
    return M
q_cpu = x0 @ dw(f'text/layers/{layer}/gdn/query',2048).T
k_cpu = x0 @ dw(f'text/layers/{layer}/gdn/key',2048).T
v_cpu = x0 @ dw(f'text/layers/{layer}/gdn/value',6144).T

# CPU conv: 需 Wc + 历史(0 初始化 prefill)。conv 后 q 才是引擎 q
conv_off,conv_sh,_ = obj_of(f'text/layers/{layer}/gdn/convolution')
taps,ch = conv_sh[0],conv_sh[1]
cu = np.frombuffer(data[HDR+conv_off:HDR+conv_off+taps*ch*2],dtype='<u2').astype('<u4')
Wc = (cu<<np.uint32(16)).view('<f4').reshape(taps,ch)
# prefill token0: conv_state 全 0, y = Wc[3]*qkv0
qkv0 = np.concatenate([q_cpu, k_cpu, v_cpu])
conv0 = Wc[3]*qkv0  # 只当前 tap (state=0)
qkv_c0 = silu(conv0)
q0 = qkv_c0[:2048]; k0 = qkv_c0[2048:4096]; v0 = qkv_c0[4096:]
print('=== token0 conv 后对比（CPU vs 引擎）===')
print('q0 cos: %.6f' % cos(q0, q_eng.reshape(112,2048)[0]))
print('k0 cos: %.6f' % cos(k0, k_eng.reshape(112,2048)[0]))
print('v0 cos: %.6f' % cos(v0, v_eng.reshape(112,6144)[0]))