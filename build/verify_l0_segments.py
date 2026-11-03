# layer0 prefill 分段验证（13:22 同 run）：
# 1) 投影: CPU h -> qkv vs 引擎 gdn_qkv
# 2) conv: CPU(引擎qkv) -> q vs 引擎 gdn_q
import numpy as np, struct, os
os.chdir('D:/ninfer-hip-migrate/build')
exec(open('layer_bisect.py').read().split('if __name__')[0])
silu = lambda x: x/(1+np.exp(-x))
def cos(a,b):
    a=np.asarray(a,np.float64).ravel(); b=np.asarray(b,np.float64).ravel()
    return float(np.dot(a,b)/max(np.linalg.norm(a)*np.linalg.norm(b),1e-30))
def bf16(name, shp):
    u=np.fromfile(name,dtype='<u2').astype('<u4')
    return (u<<np.uint32(16)).view('<f4').reshape(*shp)
layer=0; gidx=0; T=112
qkv_eng = bf16('gdn_qkv.bin',(T,10240)).astype(np.float32)  # conv 前
q_eng = bf16('gdn_q.bin',(T,2048)).astype(np.float32)        # conv 后 q
k_eng = bf16('gdn_k.bin',(T,2048)).astype(np.float32)
v_eng = bf16('gdn_v.bin',(T,6144)).astype(np.float32)
h_eng = bf16('gdn_h.bin',(T,5120)).astype(np.float32)

# --- 1) conv: CPU 用引擎 qkv 算 conv, 对比引擎 q/k/v ---
conv_off,conv_sh,_ = obj_of('text/layers/0/gdn/convolution')
taps,ch = conv_sh[0],conv_sh[1]
cu = np.frombuffer(data[HDR+conv_off:HDR+conv_off+taps*ch*2],dtype='<u2').astype('<u4')
Wc = (cu<<np.uint32(16)).view('<f4').reshape(taps,ch)
# prefill conv_state: 初始 0。但 112-token 的 conv 需要历史: token0-2 用 state, token3+ 用前值
# 引擎 conv_state_in (prefill 起始) 应为 0。CPU: 从 0 开始, 因果卷积
qkv_pad = np.zeros((T+3, ch), np.float32); qkv_pad[3:] = qkv_eng
conv_out = np.zeros((T, ch), np.float32)
for i in range(4):
    conv_out += Wc[i][None,:] * qkv_pad[i:i+T]
qkv_c = silu(conv_out)
cq = cos(qkv_c[:, :2048], q_eng)
ck = cos(qkv_c[:, 2048:4096], k_eng)
cv = cos(qkv_c[:, 4096:], v_eng)
print('=== layer0 conv: CPU(引擎qkv) vs 引擎q/k/v ===')
print('q=%.8f k=%.8f v=%.8f' % (cq, ck, cv))
print('q norms: cpu=%.4f eng=%.4f' % (np.linalg.norm(qkv_c[:,:2048]), np.linalg.norm(q_eng)))

# --- 2) 投影: CPU h->qkv vs 引擎 gdn_qkv ---
# 需要 x = h/(inv*(w+1)) 反推。h 是 rmsnorm 后。
in_off,_,_ = obj_of('text/layers/0/input_norm'); inw = read_bf16_obj(in_off, 5120)
def dw(bk, rows):
    off,sh,fmt = obj_of(bk)
    bpb=BB[fmt]; deqfn=DEQF[fmt]; nblk=sh[1]//256; rb=nblk*bpb
    M=np.zeros((rows,sh[1]),np.float32)
    for r in range(rows):
        base=HDR+off+r*rb
        M[r]=np.concatenate([deqfn(data[base+bb*bpb:base+(bb+1)*bpb]) for bb in range(nblk)])
    return M
# token0
h0 = h_eng[0]; y0 = h0/(inw+1.0); s = 1.0
for _ in range(80):
    xr = y0*s; s = float(np.sqrt(np.mean(xr.astype(np.float64)**2)+1e-6))
x0 = (y0*s).astype(np.float32)
qW = dw('text/layers/0/gdn/query',2048)
kW = dw('text/layers/0/gdn/key',2048)
vW = dw('text/layers/0/gdn/value',6144)
qkv_cpu0 = np.concatenate([x0@qW.T, x0@kW.T, x0@vW.T])
print('=== layer0 投影: CPU(x0) vs 引擎 qkv token0 ===')
print('qkv cos=%.8f |cpu|=%.4f |eng|=%.4f' % (cos(qkv_cpu0, qkv_eng[0]), np.linalg.norm(qkv_cpu0), np.linalg.norm(qkv_eng[0])))
# 对比 h: CPU rmsnorm 反推 vs 引擎 h
invt = float(1.0/np.sqrt(np.mean(x0.astype(np.float64)**2)+1e-6))
h_cpu0 = (x0*invt*(inw+1.0)).astype(np.float32)
print('h_cpu0 vs h_eng0 cos=%.8f' % cos(h_cpu0, h_eng[0]))