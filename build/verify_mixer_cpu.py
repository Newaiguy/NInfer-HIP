# 决定性验证: CPU 完整复现 layer0 GDN mixer (paris 16-token, 同 run 08:31)
# 链条: embed -> rmsnorm(+1) -> h -> 投影 qkv/z -> conv4+silu -> q/k/v
#       -> scan(g/beta) -> o -> gated_rmsnorm(o,ssm_norm,z) -> on -> o_proj(+residual) -> x
# 对比引擎同 run: gdn_h/h, gdn_qkv(投影), gdn_q/k/v(conv后), gdn_z(投影z),
#                 gdn_o(scan后), gdn_on(gated后), gdn_mixer_x_before(residual),
#                 gdn_mixer_x(o_proj后), layers: gdn[layer0]
import numpy as np, struct, os
os.chdir('D:/ninfer-hip-migrate/build')
exec(open('layer_bisect.py').read().split('if __name__')[0])
silu = lambda x: x/(1+np.exp(-x))
def cos(a,b):
    a=np.asarray(a,np.float64).ravel(); b=np.asarray(b,np.float64).ravel()
    return float(np.dot(a,b)/max(np.linalg.norm(a)*np.linalg.norm(b),1e-30))
def bf16_raw(data, shp):
    u=np.frombuffer(data,dtype='<u2').astype('<u4')
    return (u<<np.uint32(16)).view('<f4').reshape(*shp)
def bf16_file(name, shp):
    return bf16_raw(open(name,'rb').read(), shp)
def deqmat(bk,rows):
    off,sh,fmt=obj_of(bk); bpb=BB[fmt]; deqfn=DEQF[fmt]; nblk=sh[1]//256; rb=nblk*bpb
    M=np.zeros((rows,sh[1]),np.float32)
    for r in range(rows):
        base=HDR+off+r*rb
        M[r]=np.concatenate([deqfn(data[base+bb*bpb:base+(bb+1)*bpb]) for bb in range(nblk)])
    return M
D=open('layers_z.bin','rb').read()
recs={}; pos=0
while pos+72<=len(D):
    h2=struct.unpack('<18i',D[pos:pos+72]); d,ll,tt=h2[15],h2[16],h2[17]
    tag=D[pos:pos+15].split(b'\0')[0].decode('ascii','replace')
    recs.setdefault((tag,ll),[]).append((d,tt,pos+72)); pos+=72+d*tt*2
def get(tag,ll,idx=0):
    d,tt,p=recs[(tag,ll)][idx]
    return bf16_raw(D[p:p+d*tt*2], (tt,d))  # [T,D]
print('records:', sorted(recs.keys())[:20])
T=16; Dd,Hq,Hv=128,16,48; scale=1.0/np.sqrt(Dd)
def l2norm(xm): return xm/np.sqrt((xm*xm).sum(axis=-1,keepdims=True)+1e-6)

# 1) 输入 x = embed
x = get('embed',-1,0).astype(np.float64)   # [16,5120]
print('1) x = embed: %s' % (x.shape,))

# 2) rmsnorm -> h (Offset +1)
in_off,_,_=obj_of('text/layers/0/input_norm'); inw=read_bf16_obj(in_off,5120)
inv=1.0/np.sqrt(np.mean(x**2,axis=1,keepdims=True)+1e-6)
h=(x*inv*(1.0+inw)[None,:])
h_eng=bf16_file('gdn_h.bin',(T,5120)).astype(np.float64)
print('2) h vs 引擎 gdn_h: cos=%.8f |cpu|=%.4f |eng|=%.4f' % (cos(h,h_eng),np.linalg.norm(h),np.linalg.norm(h_eng)))

# 3) 投影 qkv + z
qW=deqmat('text/layers/0/gdn/query',2048); kW=deqmat('text/layers/0/gdn/key',2048)
vW=deqmat('text/layers/0/gdn/value',6144); zW=deqmat('text/layers/0/gdn/z',6144)
h32=h.astype(np.float32)
q=h32@qW.T; k=h32@kW.T; v=h32@vW.T; z=h32@zW.T
qkv=np.concatenate([q,k,v],axis=1)
qkv_eng=bf16_file('gdn_qkv.bin',(T,10240)).astype(np.float32)
print('3) qkv vs 引擎 gdn_qkv: cos=%.8f ratio=%.4f (引擎norm/CPUnorm)' % (cos(qkv,qkv_eng), np.linalg.norm(qkv_eng)/np.linalg.norm(qkv)))
z_eng=bf16_file('gdn_z.bin',(T,6144)).astype(np.float32)
print('   z vs 引擎 gdn_z: cos=%.8f' % cos(z,z_eng))

# 4) conv (4-tap, 左padding state 0) + silu
conv_off,conv_sh,_=obj_of('text/layers/0/gdn/convolution')
taps,ch=conv_sh[0],conv_sh[1]
cu=np.frombuffer(data[HDR+conv_off:HDR+conv_off+taps*ch*2],dtype='<u2').astype('<u4')
Wc=(cu<<np.uint32(16)).view('<f4').reshape(taps,ch)
qkv_pad=np.zeros((T+taps-1,ch),np.float32); qkv_pad[taps-1:]=qkv
co=np.zeros((T,ch),np.float32)
for i in range(taps): co+=Wc[i][None,:]*qkv_pad[i:i+T]
qkv_c=silu(co)
qc_,kc_,vc_=qkv_c[:,:2048],qkv_c[:,2048:4096],qkv_c[:,4096:]
q_eng=bf16_file('gdn_q.bin',(T,2048)).astype(np.float32)
k_eng=bf16_file('gdn_k.bin',(T,2048)).astype(np.float32)
v_eng=bf16_file('gdn_v.bin',(T,6144)).astype(np.float32)
print('4) conv q/k/v vs 引擎: q=%.8f k=%.8f v=%.8f' % (cos(qc_,q_eng),cos(kc_,k_eng),cos(vc_,v_eng)))

# 5) gate g/beta (用 h)
ap_off,_,_=obj_of('text/layers/0/gdn/a_projection'); Wa=read_bf16_obj(ap_off,48*5120).reshape(48,5120).astype(np.float64)
bp_off,_,_=obj_of('text/layers/0/gdn/b_projection'); Wb=read_bf16_obj(bp_off,48*5120).reshape(48,5120).astype(np.float64)
a_off,_,_=obj_of('text/layers/0/gdn/a_log'); alog=read_f32_obj(a_off,48)
d_off,_,_=obj_of('text/layers/0/gdn/dt_bias'); dtb=read_f32_obj(d_off,48)
sp=lambda v: np.log1p(np.exp(-np.abs(v)))+np.maximum(v,0)
h64=h.astype(np.float64)
g_all=-np.exp(alog)*sp(h64@Wa.T+dtb)
beta_all=1.0/(1.0+np.exp(-(h64@Wb.T)))
g_eng=np.fromfile('gdn_g.bin',dtype='<f4').reshape(T,48).astype(np.float64)   # [T,48]
b_eng=np.fromfile('gdn_beta.bin',dtype='<f4').reshape(T,48).astype(np.float64)
print('5) g vs 引擎: cos=%.8f beta vs 引擎: cos=%.8f' % (cos(g_all,g_eng), cos(beta_all,b_eng)))

# 6) scan (g/beta + q/k/v) -> o  (用引擎 q/k/v 隔离投影+conv 误差, 或 CPU qkv? 先用 CPU 全程)
qm=qc_.reshape(T,Hq,Dd); km=kc_.reshape(T,Hq,Dd); vm=vc_.reshape(T,Hv,Dd)
kn=l2norm(km.astype(np.float64)); qn=l2norm(qm.astype(np.float64))
o=np.zeros((T,Hv,Dd),np.float64); state=np.zeros((Hv,Dd,Dd),np.float64)
for t in range(T):
    for vh in range(Hv):
        qh=vh//(Hv//Hq)
        alpha=float(np.exp(g_all[t,vh])); bv=float(beta_all[t,vh])
        partial=state[vh]@kn[t,qh]
        delta=bv*(vm[t,vh]-alpha*partial)
        state[vh]=alpha*state[vh]+np.outer(delta,kn[t,qh])
        o[t,vh]=(state[vh]@qn[t,qh])*scale
o_eng=bf16_file('gdn_o_0_s0.bin',(T,Hv,Dd)).astype(np.float64)
print('6) CPU scan o vs 引擎 gdn_o: cos=%.8f |cpu|=%.4f |eng|=%.4f' % (cos(o,o_eng),np.linalg.norm(o),np.linalg.norm(o_eng)))
for t in [0,1,15]:
    print('   t%d: cos=%.8f' % (t,cos(o[t],o_eng[t])))

# 7) gated_rmsnorm: on = rmsnorm(o) * ssm_norm * silu(z)   (rmsnorm over 6144 per token)
n_off,_,_=obj_of('text/layers/0/gdn/norm'); wn=read_bf16_obj(n_off,6144).astype(np.float64)  # ssm_norm
o2=o.reshape(T,Hv*Dd)
inv7=1.0/np.sqrt(np.mean(o2**2,axis=1,keepdims=True)+1e-6)
zr=z_eng.reshape(T,Hv*Dd).astype(np.float64)
on_cpu=o2*inv7*wn[None,:]*silu(zr)
on_eng=bf16_file('gdn_on_0_s0.bin',(T,Hv*Dd)).astype(np.float64)
print('7) gated_rmsnorm on vs 引擎 gdn_on: cos=%.8f' % cos(on_cpu,on_eng))

# 8) o_proj: x' = x + on @ outW.T  (residual)
outW=deqmat('text/layers/0/gdn/output',5120)   # [5120,6144]
x_out=(x + on_cpu@outW.T).astype(np.float64)
x_res=bf16_file('gdn_mixer_x_before.bin',(T,5120)).astype(np.float64)
x_after=bf16_file('gdn_mixer_x.bin',(T,5120)).astype(np.float64)
g0=get('gdn',0,0).astype(np.float64)
print('8) residual x vs 引擎 gdn_mixer_x_before: cos=%.8f' % cos(x,x_res))
print('   mixer x vs 引擎 gdn_mixer_x: cos=%.8f |cpu|=%.4f |eng|=%.4f' % (cos(x_out,x_after),np.linalg.norm(x_out),np.linalg.norm(x_after)))
print('   mixer x vs 引擎 layers.gdn[0]: cos=%.8f' % cos(x_out,g0))
# on_cpu 单独投影(无残差)对拍
print('   on@outW vs 引擎(gdn_mixer_x - x_res): cos=%.8f' % cos(on_cpu@outW.T, x_after-x_res))
print('   首token: cpu[:6]=%s' % np.round(x_out[0,:6],3))
print('            eng[:6]=%s' % np.round(x_after[0,:6],3))