# 最终裁决：CPU 复算 layer37 prefill GDN（112-token 同 run merged8）
# 用 layer_s8.bin 的 gdn-in[28] 作输入，CPU 全链算 o/on，对比引擎 gdn_o_28_s0/gdn_on_28_s0
import numpy as np, struct, os
os.chdir('D:/ninfer-hip-migrate/build')
# 用 layer_s8.bin 作为 D
if os.path.exists('layers_fix.bin'):
    os.remove('layers_fix.bin')
import shutil; shutil.copyfile('layer_s8.bin','layers_fix.bin')
exec(open('layer_bisect.py').read().split('if __name__')[0])
silu = lambda x: x/(1+np.exp(-x))
def cos(a,b):
    a=np.asarray(a,np.float64).ravel(); b=np.asarray(b,np.float64).ravel()
    return float(np.dot(a,b)/max(np.linalg.norm(a)*np.linalg.norm(b),1e-30))
def bf16(name):
    u=np.fromfile(name,dtype='<u2').astype('<u4')
    return (u<<np.uint32(16)).view('<f4')
def get0(tag, l, idx=0):
    items = RECS_LIST[(tag, l)]
    d, tt, p = items[idx]
    u = np.frombuffer(D[p:p+d*tt*2], dtype='<u2').astype('<u4')
    return (u << np.uint32(16)).view('<f4').reshape(d, tt).T  # [T, dim]
layer=37; gidx=28; T=112

# 输入: 引擎 gdn-in[28] 第一条 (112-token prefill, 同 run)
RECS_LIST = {}
pos = 0
while pos + 72 <= len(D):
    h2 = struct.unpack('<18i', D[pos:pos+72]); d, ll, tt = h2[15], h2[16], h2[17]
    tag = D[pos:pos+15].split(b'\0')[0].decode('ascii', 'replace')
    RECS_LIST.setdefault((tag, ll), []).append((d, tt, pos+72))
    pos += 72 + d*tt*2
x = get0('gdn-in', gidx, 0).astype(np.float32)
print('x shape (prefill, first record):', x.shape, '|x0|=', np.linalg.norm(x[0]))

# 1) rmsnorm
in_off,_,_ = obj_of(f'text/layers/{layer}/input_norm'); inw = read_bf16_obj(in_off, 5120)
inv = (1.0/np.sqrt(np.mean(x.astype(np.float64)**2,axis=1,keepdims=True)+1e-6)).astype(np.float32)
h = (x.astype(np.float32)*inv*(inw+1.0)).astype(np.float32)

# 2) q/k/v/z 投影
def dw(bk, rows):
    off,sh,fmt = obj_of(bk)
    bpb=BB[fmt]; deqfn=DEQF[fmt]; nblk=sh[1]//256; rb=nblk*bpb
    M=np.zeros((rows,sh[1]),np.float32)
    for r in range(rows):
        base=HDR+off+r*rb
        M[r]=np.concatenate([deqfn(data[base+bb*bpb:base+(bb+1)*bpb]) for bb in range(nblk)])
    return M
import time
t0=time.time()
q = h @ dw(f'text/layers/{layer}/gdn/query',2048).T
k = h @ dw(f'text/layers/{layer}/gdn/key',2048).T
v = h @ dw(f'text/layers/{layer}/gdn/value',6144).T
z = h @ dw(f'text/layers/{layer}/gdn/z',6144).T
print('proj done %.0fs' % (time.time()-t0))

# 3) conv (4-tap, zero state)
conv_off,conv_sh,_ = obj_of(f'text/layers/{layer}/gdn/convolution')
taps,ch = conv_sh[0],conv_sh[1]
cu = np.frombuffer(data[HDR+conv_off:HDR+conv_off+taps*ch*2],dtype='<u2').astype('<u4')
Wc = (cu<<np.uint32(16)).view('<f4').reshape(taps,ch)
qkv = np.concatenate([q,k,v],axis=1)
qkv_pad = np.zeros((T+3,ch),np.float32); qkv_pad[3:]=qkv
conv_out = np.zeros((T,ch),np.float32)
for i in range(4): conv_out += Wc[i][None,:]*qkv_pad[i:i+T]
qkv_c = silu(conv_out)
qc_,kc_,vc_ = qkv_c[:,:2048],qkv_c[:,2048:4096],qkv_c[:,4096:]

# 4) g/beta
ap_off,_,_ = obj_of(f'text/layers/{layer}/gdn/a_projection'); Wa = read_bf16_obj(ap_off,48*5120).reshape(48,5120)
bp_off,_,_ = obj_of(f'text/layers/{layer}/gdn/b_projection'); Wb = read_bf16_obj(bp_off,48*5120).reshape(48,5120)
a_off,_,_ = obj_of(f'text/layers/{layer}/gdn/a_log'); alog = read_f32_obj(a_off,48)
d_off,_,_ = obj_of(f'text/layers/{layer}/gdn/dt_bias'); dtb = read_f32_obj(d_off,48)
def softplus(v): return np.log1p(np.exp(-np.abs(v)))+np.maximum(v,0)
x_gated = x.astype(np.float64)*(inw.astype(np.float64)+1.0)
g_all = -np.exp(alog)*softplus((Wa@x_gated.T).T*inv+dtb)
beta_all = 1.0/(1.0+np.exp(-(Wb@x_gated.T).T*inv))

# 5) scan (zero state 起步)
Dd,Hq,Hv = 128,16,48; scale = 1.0/np.sqrt(Dd)
def l2norm(xm): return xm/np.sqrt((xm*xm).sum(axis=-1,keepdims=True)+1e-6)
qm = qc_.reshape(T,Hq,Dd); km = kc_.reshape(T,Hq,Dd); vm = vc_.reshape(T,Hv,Dd)
kn = l2norm(km); qn = l2norm(qm)
o = np.zeros((T,Hv,Dd),np.float32)
state = np.zeros((Hv,Dd,Dd),np.float64)
for t in range(T):
    for vh in range(Hv):
        qh = vh//(Hv//Hq)
        alpha = float(np.exp(g_all[t,vh])); bv = float(beta_all[t,vh])
        partial = state[vh]@kn[t,qh]
        delta = bv*(vm[t,vh]-alpha*partial)
        state[vh] = alpha*state[vh]+np.outer(delta,kn[t,qh])
        o[t,vh] = (state[vh]@qn[t,qh]).astype(np.float32)*scale

# 对比引擎 o
o_eng = bf16('gdn_o_28_s0.bin')  # 布局? 试 (48,128,T) vs (T,48,128)
print('eng o len:', len(o_eng))
for layout in ['vhdt','t_vh_d']:
    if layout=='vhdt':
        oe = o_eng.reshape(48,128,T)
        # cpu o is (T,Hv,Dd) => c = oe[:,:,t] vs o[t]
        c_all = cos(o, oe.transpose(2,0,1))
        c0 = cos(o[0], oe[:,:,0]); c15 = cos(o[15], oe[:,:,15])
    else:
        oe = o_eng.reshape(T,48,128)
        c_all = cos(o, oe)
        c0 = cos(o[0], oe[0]); c15 = cos(o[15], oe[15])
    print(f'[{layout}] o cos(all)={c_all:.8f} t0={c0:.6f} t15={c15:.6f}')