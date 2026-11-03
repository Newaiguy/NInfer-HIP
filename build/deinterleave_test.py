# 终极验证：conv state/weight stride-3/4 交织布局
# state 内存 = c*3+t (channel 外层, 3 tap 内层交织)
# weight 内存 = c*4+t (channel 外层, 4 tap 内层交织)
# 解交织后复算 decode conv, 看 q/k/v 是否全对
import numpy as np
exec(open('gdn_chain_isolate.py').read().split('# 1) input_norm')[0])
def silu(x): return x/(1+np.exp(-x))

layer=0; s=1; k=5120
x1 = get_all('gdn-in', layer)[s][0].astype(np.float32)
in_off, in_sh, _ = obj_of(f'text/layers/{layer}/input_norm')
inw = read_bf16_obj(in_off, k)
inv = 1.0/np.sqrt(np.mean(x1.astype(np.float64)**2) + 1e-6)
h = (x1.astype(np.float32) * float(inv) * (inw + 1.0)).astype(np.float32)
def proj(bk, rows):
    off, sh, fmt = obj_of(bk)
    return matmul_quant(off, rows, k, fmt, h)
q_cpu=proj(f'text/layers/{layer}/gdn/query',2048); k_cpu=proj(f'text/layers/{layer}/gdn/key',2048); v_cpu=proj(f'text/layers/{layer}/gdn/value',6144)
p_cpu = np.concatenate([q_cpu, k_cpu, v_cpu])

# conv state: 文件 flat = c*3+t 交织
cs_flat = bf('conv_state_in_0_s1.bin').reshape(-1).astype(np.float32)  # 30720 = 10240*3
cs_cont = np.zeros((10240, 3), np.float32)
for c in range(10240):
    for t in range(3):
        cs_cont[c, t] = cs_flat[c*3 + t]

# conv weight: 文件 flat = c*4+t 交织?
conv_off, conv_sh, _ = obj_of(f'text/layers/{layer}/gdn/convolution')
cu=np.frombuffer(data[HDR+conv_off:HDR+conv_off+4*10240*2],dtype='<u2').astype('<u4')
W_flat = (cu << np.uint32(16)).view('<f4')  # 40960 = 10240*4
W_cont = np.zeros((4, 10240), np.float32)
for c in range(10240):
    for t in range(4):
        W_cont[t, c] = W_flat[c*4 + t]

# 两种读法都算
def conv_with(Wc, cs):
    acc = Wc[0]*cs[:,0] + Wc[1]*cs[:,1] + Wc[2]*cs[:,2] + Wc[3]*p_cpu
    return silu(acc).astype(np.float32)

qe=bf('gdn_q_0_s1.bin'); ke=bf('gdn_k_0_s1.bin'); ve=bf('gdn_v_0_s1.bin')
eng=np.concatenate([qe,ke,ve])
def cos(a,b):
    a=np.asarray(a,np.float64).ravel(); b=np.asarray(b,np.float64).ravel()
    return float(np.dot(a,b)/max(np.linalg.norm(a)*np.linalg.norm(b),1e-30))

# 方法A: 连续读 (原脚本)
W_A = W_flat.reshape(4,10240)
cs_A = cs_flat.reshape(10240,3)
outA = conv_with(W_A, cs_A)
# 方法B: 解交织
outB = conv_with(W_cont, cs_cont)

for nm, out in [('连续读 A', outA), ('解交织 B', outB)]:
    print('=== %s ===' % nm)
    print('  overall cos=%.5f' % cos(out, eng))
    print('  q cos=%.5f k cos=%.5f v cos=%.5f' % (cos(out[:2048],qe), cos(out[2048:4096],ke), cos(out[4096:],ve)))

# 也试试 W 交织 但 state 连续 / 反之
cs_c = cs_flat.reshape(10240,3)
outC = conv_with(W_cont, cs_c)
print('=== W解交织 + state连续 ===  q=%.5f k=%.5f v=%.5f' % (cos(outC[:2048],qe),cos(outC[2048:4096],ke),cos(outC[4096:],ve)))