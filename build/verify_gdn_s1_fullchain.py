# decode s1 (第2步, 循环起点) GDN mixer 全链对拍 —— 同 run 全套 dump (10-26 12:34)
# 输入: gdn_h_0_s1 (norm后), gdn_g/beta_0_s1, gdn_state_in_0_s1 (fp32)
# 引擎 q/k/v_0_s1 = conv 输出; z_0_s1 = z 输出
# 验证: 1) h->g/beta/投影  2) conv(state_in+h) -> q/k/v 对拍  3) scan(state_in) -> o 对拍  4) gated_rmsnorm -> on 对拍
import numpy as np, os
exec(open('layer_bisect.py').read().split('if __name__')[0])
silu=lambda x:x/(1+np.exp(-x))
def bf(n, shp=None):
    u=np.fromfile(n,dtype='<u2').astype('<u4'); f=(u<<np.uint32(16)).view('<f4')
    return f.reshape(*shp) if shp else f
def cos(a,b):
    a=np.asarray(a,np.float64).ravel(); b=np.asarray(b,np.float64).ravel()
    return float(np.dot(a,b)/max(np.linalg.norm(a)*np.linalg.norm(b),1e-30))
def dm(bk,rows):
    off,sh,fmt=obj_of(bk); bb=BB[fmt]; fn=DEQF[fmt]; nb=sh[1]//256; rb=nb*bb; M=np.zeros((rows,sh[1]),np.float32)
    for r in range(rows):
        base=HDR+off+r*rb; M[r]=np.concatenate([fn(data[base+i*bb:base+(i+1)*bb]) for i in range(nb)])
    return M

gidx, step = 0, 1
h = bf('gdn_h_%d_s%d.bin'%(gidx,step),(1,5120)).astype(np.float32)
g_eng = np.fromfile('gdn_g_%d_s%d.bin'%(gidx,step),dtype='<f4')
bt_eng = np.fromfile('gdn_beta_%d_s%d.bin'%(gidx,step),dtype='<f4')
st = np.fromfile('gdn_state_in_%d_s%d.bin'%(gidx,step),dtype='<f4').reshape(48,128,128).astype(np.float64)
o_eng = bf('gdn_o_%d_s%d.bin'%(gidx,step)).reshape(48,128).astype(np.float64)
on_eng = bf('gdn_on_%d_s%d.bin'%(gidx,step)).reshape(48,128).astype(np.float64)
x = bf('gdn_x_after_0.bin').reshape(1,5120).astype(np.float64)  # o_proj 后 residual (最后一步覆盖=s2? 需对照)

print('h norm=%.3f  state norm=%.3f  o_eng norm=%.3f  on_eng norm=%.3f' % (
    np.linalg.norm(h), np.linalg.norm(st), np.linalg.norm(o_eng), np.linalg.norm(on_eng)))

# 1. 验证 g/beta 投影: g=-exp(a_log)*softplus(h@Wa+dt_bias), beta=sigmoid(h@Wb)
real = gidx + gidx//3
in_off,_,_=obj_of('text/layers/%d/input_norm'%real); inw=read_bf16_obj(in_off,5120).astype(np.float64)
h64 = (h.astype(np.float64) * (1.0/np.sqrt(np.mean(h.astype(np.float64)**2,axis=1,keepdims=True)+1e-6)) * (1.0+inw)[None,:])
# 注意: gdn_h dump 是 norm 后 (gdn_norm_control 输出), 直接用它做投影
ap_off,_,_=obj_of('text/layers/%d/gdn/a_projection'%real); Wa=read_bf16_obj(ap_off,48*5120).reshape(48,5120).astype(np.float64)
bp_off,_,_=obj_of('text/layers/%d/gdn/b_projection'%real); Wb=read_bf16_obj(bp_off,48*5120).reshape(48,5120).astype(np.float64)
a_off,_,_=obj_of('text/layers/%d/gdn/a_log'%real); alog=read_f32_obj(a_off,48)
d_off,_,_=obj_of('text/layers/%d/gdn/dt_bias'%real); dtb=read_f32_obj(d_off,48)
sp=lambda v: np.log1p(np.exp(-np.abs(v)))+np.maximum(v,0)
g_cpu = -np.exp(alog)*sp(h64@Wa.T+dtb)
bt_cpu = 1.0/(1.0+np.exp(-(h64@Wb.T)))
print('g: cos=%.8f  beta: cos=%.8f' % (cos(g_cpu,g_eng), cos(bt_cpu,bt_eng)))

# 2. scan: st[vh] = alpha*st[vh] + beta*(v - alpha*partial)⊗kn
qW=dm('text/layers/%d/gdn/query'%real,2048); kW=dm('text/layers/%d/gdn/key'%real,2048)
vW=dm('text/layers/%d/gdn/value'%real,6144); zW=dm('text/layers/%d/gdn/z'%real,6144)
q_eng = bf('gdn_q_%d_s%d.bin'%(gidx,step)).reshape(16,128).astype(np.float64)
k_eng = bf('gdn_k_%d_s%d.bin'%(gidx,step)).reshape(16,128).astype(np.float64)
v_eng = bf('gdn_v_%d_s%d.bin'%(gidx,step)).reshape(48,128).astype(np.float64)
z_eng = bf('gdn_z_%d_s%d.bin'%(gidx,step)).reshape(48,128).astype(np.float64)
# conv 验证 (同 run): h->投影->conv(state_in)+silu
p = np.concatenate([h@qW.T, h@kW.T, h@vW.T],axis=1)[0]
conv_off,conv_sh,_=obj_of('text/layers/%d/gdn/convolution'%real)
cu=np.frombuffer(data[HDR+conv_off:HDR+conv_off+conv_sh[0]*conv_sh[1]*2],dtype='<u2').astype('<u4')
Wc=(cu<<np.uint32(16)).view('<f4').reshape(conv_sh)
csi = bf('conv_state_in_%d_s%d.bin'%(gidx,step),(3,10240)).astype(np.float32)
out_c=silu(csi[0]*Wc[0]+csi[1]*Wc[1]+csi[2]*Wc[2]+p*Wc[3])
print('conv q: cos=%.8f  k: cos=%.8f  v: cos=%.8f' % (
    cos(out_c[:2048],q_eng.ravel()), cos(out_c[2048:4096],k_eng.ravel()), cos(out_c[4096:],v_eng.ravel())))
# z 投影
z_cpu = h.astype(np.float32)@zW.T
print('z: cos=%.8f' % cos(z_cpu.ravel(),z_eng.ravel()))

# 3. scan -> o
Hq,Hv,Dd=16,48,128; scale=1.0/np.sqrt(Dd)
def l2norm(xm): return xm/np.sqrt((xm*xm).sum(axis=-1,keepdims=True)+1e-6)
kn=l2norm(k_eng); qn=l2norm(q_eng)
st2=st.copy(); o_cpu=np.zeros((48,128),np.float64)
for vh in range(Hv):
    qh=vh//(Hv//Hq)
    alpha=float(np.exp(g_eng[vh])); bv=float(bt_eng[vh])
    partial=st2[vh]@kn[qh]
    delta=bv*(v_eng[vh]-alpha*partial)
    st2[vh]=alpha*st2[vh]+np.outer(delta,kn[qh])
    o_cpu[vh]=(st2[vh]@qn[qh])*scale
print('scan o: cos=%.8f  normratio=%.4f' % (cos(o_cpu,o_eng), np.linalg.norm(o_cpu)/np.linalg.norm(o_eng)))

# 4. gated_rmsnorm -> on
n_off,_,_=obj_of('text/layers/%d/gdn/norm'%real); wn=read_bf16_obj(n_off,128).astype(np.float64)
inv7=1.0/np.sqrt((o_cpu**2).mean(axis=1,keepdims=True)+1e-6)
on_cpu=o_cpu*inv7*wn*silu(z_eng)
print('gated_rmsnorm on: cos=%.8f  normratio=%.4f' % (cos(on_cpu,on_eng), np.linalg.norm(on_cpu)/np.linalg.norm(on_eng)))

# 5. o_proj residual -> x_after (注意 x_after 无步号, 被最后一步覆盖, 这里仅看当前步期望)
outW=dm('text/layers/%d/gdn/output'%real,5120)
x_cpu = h.astype(np.float64)[0] + (on_cpu.reshape(1,-1)@outW.T)[0]
print('x_after(预期): norm=%.3f  x_after(引擎dump, 可能是最后步): norm=%.3f  cos=%.8f' % (
    np.linalg.norm(x_cpu), np.linalg.norm(x), cos(x_cpu, x)))
