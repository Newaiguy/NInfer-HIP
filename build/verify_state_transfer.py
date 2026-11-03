# 最终裁决：CPU prefill 112-token layer0 GDN state vs 引擎 decode step1 state_in（同 run 15:37）
import numpy as np, struct, os
os.chdir('D:/ninfer-hip-migrate/build')
# 用 layer_c2.bin
os.system('copy /Y layer_c2.bin layers_fix.bin >nul 2>&1') if False else None
import shutil; shutil.copyfile('layer_c2.bin','layers_fix.bin')
exec(open('layer_bisect.py').read().split('if __name__')[0])
silu = lambda x: x/(1+np.exp(-x))
def cos(a,b):
    a=np.asarray(a,np.float64).ravel(); b=np.asarray(b,np.float64).ravel()
    return float(np.dot(a,b)/max(np.linalg.norm(a)*np.linalg.norm(b),1e-30))
def bf16(name, shp):
    u=np.fromfile(name,dtype='<u2').astype('<u4')
    return (u<<np.uint32(16)).view('<f4').reshape(*shp)
Dd,Hq,Hv = 128,16,48; scale=1.0/np.sqrt(Dd)
def l2norm(xm): return xm/np.sqrt((xm*xm).sum(axis=-1,keepdims=True)+1e-6)
# RECS for layer_c2
RECS_LIST={}
pos=0
while pos+72<=len(D):
    h2=struct.unpack('<18i',D[pos:pos+72]); d,ll,tt=h2[15],h2[16],h2[17]
    tag=D[pos:pos+15].split(b'\0')[0].decode('ascii','replace')
    RECS_LIST.setdefault((tag,ll),[]).append((d,tt,pos+72))
    pos+=72+d*tt*2
def get0(tag,l,idx=0):
    d,tt,p = RECS_LIST[(tag,l)][idx]
    u=np.frombuffer(D[p:p+d*tt*2],dtype='<u2').astype('<u4')
    return (u<<np.uint32(16)).view('<f4').reshape(d,tt).T
T=112; layer=0; gidx=0
# prefill 输入 gdn-in[0]（第一条 112）
x = get0('gdn-in',0,0).astype(np.float32)
print('prefill x shape:', x.shape)
def dw(bk, rows):
    off,sh,fmt = obj_of(bk)
    bpb=BB[fmt]; deqfn=DEQF[fmt]; nblk=sh[1]//256; rb=nblk*bpb
    M=np.zeros((rows,sh[1]),np.float32)
    for r in range(rows):
        base=HDR+off+r*rb
        M[r]=np.concatenate([deqfn(data[base+bb*bpb:base+(bb+1)*bpb]) for bb in range(nblk)])
    return M
# rmsnorm h
in_off,_,_ = obj_of('text/layers/0/input_norm'); inw = read_bf16_obj(in_off,5120)
inv = (1.0/np.sqrt(np.mean(x.astype(np.float64)**2,axis=1,keepdims=True)+1e-6)).astype(np.float32)
h = (x.astype(np.float32)*inv*(inw+1.0)).astype(np.float32)
# 投影
qW=dw('text/layers/0/gdn/query',2048); kW=dw('text/layers/0/gdn/key',2048); vW=dw('text/layers/0/gdn/value',6144)
q = h@qW.T; k = h@kW.T; v = h@vW.T
# conv (4-tap, state=0 起)
conv_off,conv_sh,_ = obj_of('text/layers/0/gdn/convolution')
taps,ch=conv_sh[0],conv_sh[1]
cu=np.frombuffer(data[HDR+conv_off:HDR+conv_off+taps*ch*2],dtype='<u2').astype('<u4')
Wc=(cu<<np.uint32(16)).view('<f4').reshape(taps,ch)
qkv = np.concatenate([q,k,v],axis=1)
qkv_pad = np.zeros((T+3,ch),np.float32); qkv_pad[3:]=qkv
conv_out = np.zeros((T,ch),np.float32)
for i in range(4): conv_out += Wc[i][None,:]*qkv_pad[i:i+T]
qkv_c = silu(conv_out)
qc_,kc_,vc_ = qkv_c[:,:2048],qkv_c[:,2048:4096],qkv_c[:,4096:]
# g/beta
ap_off,_,_ = obj_of('text/layers/0/gdn/a_projection'); Wa = read_bf16_obj(ap_off,48*5120).reshape(48,5120).astype(np.float64)
bp_off,_,_ = obj_of('text/layers/0/gdn/b_projection'); Wb = read_bf16_obj(bp_off,48*5120).reshape(48,5120).astype(np.float64)
a_off,_,_ = obj_of('text/layers/0/gdn/a_log'); alog = read_f32_obj(a_off,48)
d_off,_,_ = obj_of('text/layers/0/gdn/dt_bias'); dtb = read_f32_obj(d_off,48)
def softplus(v): return np.log1p(np.exp(-np.abs(v)))+np.maximum(v,0)
x_gated = x.astype(np.float64)*(inw.astype(np.float64)+1.0)
g_all = -np.exp(alog)*softplus((Wa@x_gated.T).T*inv.astype(np.float64)+dtb)
beta_all = 1.0/(1.0+np.exp(-(Wb@x_gated.T).T*inv.astype(np.float64)))
# scan 112 token 从零 state
qm = qc_.reshape(T,Hq,Dd); km = kc_.reshape(T,Hq,Dd); vm = vc_.reshape(T,Hv,Dd)
kn = l2norm(km.astype(np.float64)); qn = l2norm(qm.astype(np.float64))
state = np.zeros((Hv,Dd,Dd),np.float64)
for t in range(T):
    for vh in range(Hv):
        qh = vh//(Hv//Hq)
        alpha = float(np.exp(g_all[t,vh])); bv = float(beta_all[t,vh])
        partial = state[vh]@kn[t,qh]
        delta = bv*(vm[t,vh]-alpha*partial)
        state[vh] = alpha*state[vh]+np.outer(delta,kn[t,qh])
# 对比 decode step1 state_in
st_eng = np.fromfile('gdn_state_in_0_s1.bin',dtype='<f4').reshape(Hv,Dd,Dd).astype(np.float64)
print('CPU prefill final state vs 引擎 decode step1 state_in: cos=%.8f' % cos(state, st_eng))
print('|cpu|=%.4f |eng|=%.4f' % (np.linalg.norm(state), np.linalg.norm(st_eng)))
# 与 prefill 最后 o 也对比 (gdn_o_0_s0 若 15:37 存在)
import glob
o0=[f for f in os.listdir('.') if f.startswith('gdn_o_0_s0')]
print('prefill o dump:', o0, os.path.getsize(o0[0]) if o0 else None)