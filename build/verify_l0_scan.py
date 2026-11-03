# layer0 prefill scan 最终验证（13:22 同 run）：
# 引擎 q/k/v（conv 后 dump）+ CPU g/beta -> scan o vs 引擎 gdn_o_0_s0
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
Dd,Hq,Hv=128,16,48; scale=1.0/np.sqrt(Dd)
def l2norm(xm): return xm/np.sqrt((xm*xm).sum(axis=-1,keepdims=True)+1e-6)
q_eng = bf16('gdn_q.bin',(T,2048)).astype(np.float64)
k_eng = bf16('gdn_k.bin',(T,2048)).astype(np.float64)
v_eng = bf16('gdn_v.bin',(T,6144)).astype(np.float64)
o_eng = bf16('gdn_o_0_s0.bin',(T,Hv,Dd)).astype(np.float64)
print('q/k/v/o shapes:', q_eng.shape, v_eng.shape, o_eng.shape)
# CPU g/beta: a/b 投影 + softplus
h_eng = bf16('gdn_h.bin',(T,5120)).astype(np.float64)
in_off,_,_ = obj_of('text/layers/0/input_norm'); inw = read_bf16_obj(in_off,5120)
ap_off,_,_ = obj_of('text/layers/0/gdn/a_projection'); Wa = read_bf16_obj(ap_off,48*5120).reshape(48,5120).astype(np.float64)
bp_off,_,_ = obj_of('text/layers/0/gdn/b_projection'); Wb = read_bf16_obj(bp_off,48*5120).reshape(48,5120).astype(np.float64)
a_off,_,_ = obj_of('text/layers/0/gdn/a_log'); alog = read_f32_obj(a_off,48)
d_off,_,_ = obj_of('text/layers/0/gdn/dt_bias'); dtb = read_f32_obj(d_off,48)
def softplus(v): return np.log1p(np.exp(-np.abs(v)))+np.maximum(v,0)
# g/beta: h 是 rmsnorm 后。x_gated = x*(w+1) = h/inv. 迭代求 inv
g_all = np.zeros((T,48),np.float64); beta_all = np.zeros((T,48),np.float64)
for t in range(T):
    h0 = h_eng[t]; y0 = h0/(inw+1.0); s = 1.0
    for _ in range(80):
        xr = y0*s; s = float(np.sqrt(np.mean(xr.astype(np.float64)**2)+1e-6))
    inv = 1.0/s
    x_gated = h0 / inv   # x*(w+1)
    g_all[t] = -np.exp(alog)*softplus(Wa @ x_gated + dtb)
    beta_all[t] = 1.0/(1.0+np.exp(-(Wb @ x_gated)))
# scan: 从零 state
qm = q_eng.reshape(T,Hq,Dd); km = k_eng.reshape(T,Hq,Dd); vm = v_eng.reshape(T,Hv,Dd)
kn = l2norm(km); qn = l2norm(qm)
o = np.zeros((T,Hv,Dd),np.float64)
state = np.zeros((Hv,Dd,Dd),np.float64)
for t in range(T):
    for vh in range(Hv):
        qh = vh//(Hv//Hq)
        alpha = float(np.exp(g_all[t,vh])); bv = float(beta_all[t,vh])
        partial = state[vh]@kn[t,qh]
        delta = bv*(vm[t,vh]-alpha*partial)
        state[vh] = alpha*state[vh]+np.outer(delta,kn[t,qh])
        o[t,vh] = (state[vh]@qn[t,qh])*scale
print('layer0 prefill scan-o vs 引擎: cos=%.8f' % cos(o, o_eng))
for t in [0,1,15,111]:
    print('  t%d: cos=%.8f' % (t, cos(o[t], o_eng[t])))