# layer37 prefill GDN 分步定位（token0）：找出 prefill 路径的具体错误步骤
import numpy as np, struct, os, time
os.chdir('D:/ninfer-hip-migrate/build')
exec(open('layer_bisect.py').read().split('if __name__')[0])
silu = lambda x: x/(1+np.exp(-x))
def cos(a,b):
    a=np.asarray(a,np.float64).ravel(); b=np.asarray(b,np.float64).ravel()
    return float(np.dot(a,b)/max(np.linalg.norm(a)*np.linalg.norm(b),1e-30))
def get0(tag, l):
    d, t, p = RECS[(tag, l)]
    u = np.frombuffer(D[p:p+d*t*2], dtype='<u2').astype('<u4')
    return (u << np.uint32(16)).view('<f4').reshape(d, t).T  # [T, dim]

layer = 37; gidx = 28
x = get0('gdn-in', gidx).astype(np.float32)
eng_gdn = get0('gdn', layer).astype(np.float32)
eng_mlp = get0('mlp', layer).astype(np.float32)
print('=== layer37 prefill stepwise (token0) ===')

# 1) rmsnorm
in_off,_,_ = obj_of(f'text/layers/{layer}/input_norm'); inw = read_bf16_obj(in_off, 5120)
inv = (1.0/np.sqrt(np.mean(x.astype(np.float64)**2, axis=1, keepdims=True)+1e-6)).astype(np.float32)
h = (x.astype(np.float32)*inv*(inw+1.0)).astype(np.float32)

# 2) q/k/v/z 投影 (CPU dequant + matmul)
def dw(bk, rows):
    off, sh, fmt = obj_of(bk)
    bpb = BB[fmt]; deqfn = DEQF[fmt]
    nblk = sh[1]//256; rb = nblk*bpb
    M = np.zeros((rows, sh[1]), np.float32)
    for r in range(rows):
        base = HDR + off + r*rb
        cols = [deqfn(data[base+bb*bpb:base+(bb+1)*bpb]) for bb in range(nblk)]
        M[r] = np.concatenate(cols)
    return M
q = h @ dw(f'text/layers/{layer}/gdn/query',2048).T   # [16,2048]
k = h @ dw(f'text/layers/{layer}/gdn/key',2048).T
v = h @ dw(f'text/layers/{layer}/gdn/value',6144).T
z = h @ dw(f'text/layers/{layer}/gdn/z',6144).T

# 3) conv (4-tap causal, state=0)
conv_off,conv_sh,_ = obj_of(f'text/layers/{layer}/gdn/convolution')
taps,ch = conv_sh[0],conv_sh[1]
cu = np.frombuffer(data[HDR+conv_off:HDR+conv_off+taps*ch*2],dtype='<u2').astype('<u4')
Wc = (cu<<np.uint32(16)).view('<f4').reshape(taps,ch)
qkv = np.concatenate([q,k,v],axis=1)  # [16,10240]
qkv_pad = np.zeros((16+3,ch),np.float32); qkv_pad[3:]=qkv
conv_out = np.zeros((16,ch),np.float32)
for i in range(4): conv_out += Wc[i][None,:]*qkv_pad[i:i+16]
qkv_c = silu(conv_out)

# 4) g/beta
ap_off,_,_ = obj_of(f'text/layers/{layer}/gdn/a_projection'); Wa = read_bf16_obj(ap_off,48*5120).reshape(48,5120)
bp_off,_,_ = obj_of(f'text/layers/{layer}/gdn/b_projection'); Wb = read_bf16_obj(bp_off,48*5120).reshape(48,5120)
a_off,_,_ = obj_of(f'text/layers/{layer}/gdn/a_log'); alog = read_f32_obj(a_off,48)
d_off,_,_ = obj_of(f'text/layers/{layer}/gdn/dt_bias'); dtb = read_f32_obj(d_off,48)
def softplus(v): return np.log1p(np.exp(-np.abs(v)))+np.maximum(v,0)
x_gated = x.astype(np.float64)*(inw.astype(np.float64)+1.0)
g_all = -np.exp(alog)*softplus((Wa@x_gated.T).T*inv+dtb)
beta_all = 1.0/(1.0+np.exp(-(Wb@x_gated.T).T*inv))

# 5) scan
Dd,Hq,Hv = 128,16,48; scale = 1.0/np.sqrt(Dd)
def l2norm(xm): return xm/np.sqrt((xm*xm).sum(axis=-1,keepdims=True)+1e-6)
qc_,kc_,vc_ = qkv_c[:,:2048],qkv_c[:,2048:4096],qkv_c[:,4096:]
qm = qc_.reshape(16,Hq,Dd); km = kc_.reshape(16,Hq,Dd); vm = vc_.reshape(16,Hv,Dd)
kn = l2norm(km); qn = l2norm(qm)
o = np.zeros((16,Hv,Dd),np.float32); state = np.zeros((Hv,Dd,Dd),np.float64)
for t in range(16):
    for vh in range(Hv):
        qh = vh//(Hv//Hq)
        alpha = float(np.exp(g_all[t,vh])); bv = float(beta_all[t,vh])
        partial = state[vh]@kn[t,qh]
        delta = bv*(vm[t,vh]-alpha*partial)
        state[vh] = alpha*state[vh]+np.outer(delta,kn[t,qh])
        o[t,vh] = (state[vh]@qn[t,qh]).astype(np.float32)*scale

# 6) gated_rmsnorm + o_proj
n_off,_,_ = obj_of(f'text/layers/{layer}/gdn/norm'); normw = read_bf16_obj(n_off,Dd)
inv2 = (1.0/np.sqrt(np.mean(o.astype(np.float64)**2,axis=2,keepdims=True)+1e-6)).astype(np.float32)
zm = z.reshape(16,Hv,Dd)
on = (o.astype(np.float32)*inv2*normw[None,None,:]*silu(zm)).astype(np.float32)
on_flat = on.reshape(16,6144)
out_off,out_sh,out_fmt = obj_of(f'text/layers/{layer}/gdn/output')
outW = np.zeros((out_sh[0],out_sh[1]),np.float32)
bpb = BB[out_fmt]; deqfn = DEQF[out_fmt]; nblk = out_sh[1]//256; rb = nblk*bpb
for r in range(out_sh[0]):
    base = HDR+out_off+r*rb
    outW[r] = np.concatenate([deqfn(data[base+bb*bpb:base+(bb+1)*bpb]) for bb in range(nblk)])
delta = on_flat@outW.T
result = x+delta

# 逐步对比（token0 vs 引擎）
# 引擎没 dump prefill q/k/v/z/conv/o，只能对比最终 gdn[37]
c = cos(result, eng_gdn)
print('final GDN cos: %.8f' % c)
# 残差贡献: delta 的 cos
cd = cos(delta, eng_gdn - x)
print('delta cos: %.8f |delta|cpu=%.3f |delta|eng=%.3f' % (cd, np.linalg.norm(delta), np.linalg.norm(eng_gdn-x)))
# x 的 cos
print('x vs eng input: %.8f (should be 1.0, from gdn-in)' % cos(x, x))