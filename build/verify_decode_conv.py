# 验证 decode 步 conv（同 run state8, 112-token）：
# CPU: conv_out = Wc[0]*hist[0] + Wc[1]*hist[1] + Wc[2]*hist[2] + Wc[3]*qkv_now
#      (hist 来自 conv_state_in_28_s1, qkv_now 来自 h 投影)
# 对比引擎 gdn_q_28_s1 / gdn_k_28_s1 / gdn_v_28_s1 (conv 后)
import numpy as np, struct, os
os.chdir('D:/ninfer-hip-migrate/build')
exec(open('layer_bisect.py').read().split('if __name__')[0])
silu = lambda x: x/(1+np.exp(-x))
def cos(a,b):
    a=np.asarray(a,np.float64).ravel(); b=np.asarray(b,np.float64).ravel()
    return float(np.dot(a,b)/max(np.linalg.norm(a)*np.linalg.norm(b),1e-30))
def bf16(name, n):
    u = np.fromfile(name, dtype='<u2').reshape(-1).astype('<u4')
    return (u << np.uint32(16)).view('<f4')
layer=37; gidx=28

# 引擎 decode step1 的 conv_state (历史) 和 h (当前 rmsnorm 后)
# conv_state_in_28_s1.bin: 3x10240 bf16, 布局 [w][c]? 试两种
hist = bf16('conv_state_in_28_s1.bin', 3*10240)
h_eng = bf16('gdn_h_28_s1.bin', 5120).astype(np.float32)
print('hist len:', len(hist), 'h norm:', np.linalg.norm(h_eng))

# 当前 qkv 投影: x_rec = h / (inv*(inw+1)); 但需要 inv。h 是 rmsnorm 输出。
# CPU rmsnorm: h = x*inv*(inw+1), inv = 1/sqrt(mean(x^2)+eps)
# 反推 x: x = h / (inv*(inw+1)). 但 inv 依赖 x! 用迭代或直接: h/(inw+1) = x*inv
# => x = (h/(inw+1)) * sqrt(mean(x^2)+eps)... 无法直接。但 x*inv = h/(inw+1) =: y
# y = x/sqrt(mean(x^2)+eps) 即 x 的 L2-normalized-to-eps 形式
in_off,_,_ = obj_of(f'text/layers/{layer}/input_norm'); inw = read_bf16_obj(in_off, 5120)
y = h_eng / (inw + 1.0)   # = x * inv
# x = y / inv; inv = 1/sqrt(mean(x^2)+eps) => 需要解 x = y*sqrt(mean(x^2)+eps)
# 简化: x_norm = |y| (因为 |y| = |x|/sqrt(mean(x^2)+eps) ~ 常数)
# mean(x^2) = |x|^2/5120; 令 s = sqrt(mean(x^2)+eps), x = y*s, s = sqrt(|y|^2*s^2/5120+eps)
# s^2 = |y|^2*s^2/5120 + eps => s^2(1-|y|^2/5120) = eps
# 这个解析解只对平均意义成立。用数值迭代:
s = 1.0
for _ in range(50):
    x_rec = y * s
    s = float(np.sqrt(np.mean(x_rec.astype(np.float64)**2) + 1e-6))
x_rec = y * s
print('reconstructed x norm:', np.linalg.norm(x_rec))

# q/k/v 投影
def dw(bk, rows):
    off,sh,fmt = obj_of(bk)
    bpb=BB[fmt]; deqfn=DEQF[fmt]; nblk=sh[1]//256; rb=nblk*bpb
    M=np.zeros((rows,sh[1]),np.float32)
    for r in range(rows):
        base=HDR+off+r*rb
        M[r]=np.concatenate([deqfn(data[base+bb*bpb:base+(bb+1)*bpb]) for bb in range(nblk)])
    return M
q = x_rec @ dw(f'text/layers/{layer}/gdn/query',2048).T
k = x_rec @ dw(f'text/layers/{layer}/gdn/key',2048).T
v = x_rec @ dw(f'text/layers/{layer}/gdn/value',6144).T
qkv_now = np.concatenate([q,k,v])  # [10240]
# conv: 需要 Wc 和 hist。hist 布局试 [w][c] (3块10240) 和 [c][w]
conv_off,conv_sh,_ = obj_of(f'text/layers/{layer}/gdn/convolution')
taps,ch = conv_sh[0],conv_sh[1]
cu = np.frombuffer(data[HDR+conv_off:HDR+conv_off+taps*ch*2],dtype='<u2').astype('<u4')
Wc = (cu<<np.uint32(16)).view('<f4').reshape(taps,ch)  # [4,10240]
for layout in ['wc', 'cw']:
    if layout == 'wc':
        h0 = hist[0:10240]; h1 = hist[10240:20480]; h2 = hist[20480:30720]
    else:
        h0 = hist[0::3]; h1 = hist[1::3]; h2 = hist[2::3]
    conv_out = Wc[0]*h0 + Wc[1]*h1 + Wc[2]*h2 + Wc[3]*qkv_now
    qkv_c = silu(conv_out)
    q_eng = bf16('gdn_q_28_s1.bin', 2048)
    k_eng = bf16('gdn_k_28_s1.bin', 2048)
    v_eng = bf16('gdn_v_28_s1.bin', 6144)
    cq = cos(qkv_c[:2048], q_eng)
    ck = cos(qkv_c[2048:4096], k_eng)
    cv = cos(qkv_c[4096:], v_eng)
    print(f'layout [{layout}]: q={cq:.6f} k={ck:.6f} v={cv:.6f}')