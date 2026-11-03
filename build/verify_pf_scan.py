# 同 run scan 验证：引擎 q/k/v/h/g/beta + CPU scan => o vs 引擎 o (13:22)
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
layer=37; gidx=28; T=112
Dd,Hq,Hv = 128,16,48
scale = 1.0/np.sqrt(Dd)
def l2norm(xm): return xm/np.sqrt((xm*xm).sum(axis=-1,keepdims=True)+1e-6)

# 引擎 dump（13:22 同 run）
q_eng = bf16('gdn_pf_q_28.bin',(T,2048)).astype(np.float64)   # [T, 2048]
k_eng = bf16('gdn_pf_k_28.bin',(T,2048)).astype(np.float64)
v_eng = bf16('gdn_pf_v_28.bin',(T,6144)).astype(np.float64)
o_eng = bf16('gdn_o_28_s0.bin',(T,Hv,Dd)).astype(np.float64)  # [T,48,128]?
on_eng = bf16('gdn_on_28_s0.bin',(T,Hv,Dd)).astype(np.float64)
print('q/k/v/o/on shapes:', q_eng.shape, v_eng.shape, o_eng.shape)

# g/beta: 引擎没 dump prefill g/beta! 只有 decode _s1..。从 h+CPU 权重算:
h_eng = bf16('gdn_pf_h_28.bin',(T,5120)).astype(np.float64)
in_off,_,_ = obj_of(f'text/layers/{layer}/input_norm'); inw = read_bf16_obj(in_off, 5120)
ap_off,_,_ = obj_of(f'text/layers/{layer}/gdn/a_projection'); Wa = read_bf16_obj(ap_off,48*5120).reshape(48,5120)
bp_off,_,_ = obj_of(f'text/layers/{layer}/gdn/b_projection'); Wb = read_bf16_obj(bp_off,48*5120).reshape(48,5120)
a_off,_,_ = obj_of(f'text/layers/{layer}/gdn/a_log'); alog = read_f32_obj(a_off,48)
d_off,_,_ = obj_of(f'text/layers/{layer}/gdn/dt_bias'); dtb = read_f32_obj(d_off,48)
def softplus(v): return np.log1p(np.exp(-np.abs(v)))+np.maximum(v,0)
# g/beta 用 h 的逆：x = h/(inv*(w+1))? 但 g 依赖 x_gated = x*(inw+1) = h/inv
# 从 h 反推 x_gated: x*(w+1) = h/inv, inv = 1/sqrt(mean(x^2)+eps)
# 迭代解
inv_arr = []
for t in range(T):
    h_ = h_eng[t]; s = 1.0
    for _ in range(60):
        xg = h_ * s   # x*(w+1) = h/inv => x = h/(inv*(w+1)); g 用 x_gated=x*(w+1)=h/inv
        inv = float(np.sqrt(np.mean((xg/(inw+1.0)).astype(np.float64)**2) + 1e-6))
        s = 1.0/inv if inv > 1e-12 else 1.0
        # 上面的迭代不稳; 直接: h = x*inv*(w+1) => x = h/(inv*(w+1)); x_gated = x*(w+1) = h/inv
        # s 即 inv 的倒数? 简化: x_gated_t = h_t / inv_t, inv_t = 1/sqrt(mean(x_t^2)+eps)
        # 而 x_t = h_t/(inv_t*(w+1)); x_gated_t = h_t/inv_t; |x_t| = |h_t|/inv_t (近似的)
        break
    # 数值迭代求 x_gated
    xgt = h_.copy()
    for _ in range(80):
        xt = xgt / (inw + 1.0)
        invt = float(np.sqrt(np.mean(xt.astype(np.float64)**2) + 1e-6))
        xgt_new = h_ / invt
        if np.linalg.norm(xgt_new - xgt) < 1e-6: xgt = xgt_new; break
        xgt = xgt_new
    inv_arr.append(invt)
xg_all = np.stack([h_eng[t] / inv_arr[t] for t in range(T)])  # [T,5120] = x*(w+1)
g_all = -np.exp(alog)*softplus((Wa @ xg_all.T).T + dtb)   # [T,48]
beta_all = 1.0/(1.0+np.exp(-(Wb @ xg_all.T).T))

# scan：引擎 q/k/v + CPU g/beta + 零 state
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
print('=== scan o vs 引擎 o (用引擎 q/k/v) ===')
print('o cos (all):', cos(o, o_eng))
print('t0 cos:', cos(o[0], o_eng[0]), ' t1:', cos(o[1], o_eng[1]), ' t15:', cos(o[15], o_eng[15]), ' t111:', cos(o[111], o_eng[111]))