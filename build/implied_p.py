# 决定性：反推 engine decode step1 conv 用的投影 p
# out = silu(w0*s0 + w1*s1 + w2*s2 + w3*p)  →  p = (silu_inv(out) - w0*s0 - w1*s1 - w2*s2)/w3
# 若 s1 状态与 w 正确, 反推的 p 应该 == CPU matmul_quant 投影
import numpy as np, struct
exec(open('gdn_chain_isolate.py').read().split('# 1) input_norm')[0])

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

conv_off, conv_sh, _ = obj_of(f'text/layers/{layer}/gdn/convolution')
cu=np.frombuffer(data[HDR+conv_off:HDR+conv_off+4*10240*2],dtype='<u2').astype('<u4')
W=(cu << np.uint32(16)).view('<f4').reshape(4,10240)
cs=bf('conv_state_in_0_s1.bin').reshape(10240,3)
qe=bf('gdn_q_0_s1.bin'); ke=bf('gdn_k_0_s1.bin'); ve=bf('gdn_v_0_s1.bin')
eng=np.concatenate([qe,ke,ve])

# silu_inv(y) = y*exp(-y)+... 实际: y = silu(x) => x = silu_inv(y) = ln(y/(1-y))+y 吗? 不对.
# silu(x) = x*sigmoid(x). 反函数没有闭式, 用数值求解 (scipy 不可用, 用牛顿或 brent 太慢)
# 简化: 仅当 silu(x)=x 时 (x 大) 可近似. 不可靠.
# 换策略: 直接用 silu(x)=x*sig(x), 用双向匹配: 对每个 channel, 解一元方程 f(x)=silu(x)-y=0
# 用牛顿法 x_{n+1}=x_n - (silu(x)-y)/(sig(x)+x*sig(x)(1-sig(x)))
from scipy import optimize
def silu_inv_vec(y):
    # f(x) = x/(1+e^-x) - y, 牛顿初值 x0 = y (silu(x)~x for x large, y small negative)
    x = y.astype(np.float64).copy()
    for _ in range(50):
        sig = 1.0/(1.0+np.exp(-x))
        f = x*sig - y
        fprime = sig + x*sig*(1-sig)
        delta = f/fprime
        x = x - delta
        if np.max(np.abs(delta)) < 1e-6: break
    return x.astype(np.float32)
silu_inv = silu_inv_vec(eng.astype(np.float64))
p_implied = (silu_inv - W[0]*cs[:,0] - W[1]*cs[:,1] - W[2]*cs[:,2]) / W[3]
def cos(a,b):
    a=np.asarray(a,np.float64).ravel(); b=np.asarray(b,np.float64).ravel()
    return float(np.dot(a,b)/max(np.linalg.norm(a)*np.linalg.norm(b),1e-30))
print('反推 p vs CPU p:')
print('  overall: cos=%.5f  |p_impl|norm=%.2f  |p_cpu|norm=%.2f' % (cos(p_implied,p_cpu), np.linalg.norm(p_implied), np.linalg.norm(p_cpu)))
for seg,nm in [(0,2048,'q'),(2048,2048,'k'),(4096,6144,'v')]:
    print('  %s: cos=%.5f' % (nm, cos(p_implied[seg:seg+2048 if nm!='v' else seg+6144], p_cpu[seg:seg+2048 if nm!='v' else seg+6144])))
# 也对比反推 p vs s1 的列 (state 内容应为前一轮投影)
for j in range(3):
    print('  p_implied vs s1[:,%d]: cos=%.5f' % (j, cos(p_implied, cs[:,j])))