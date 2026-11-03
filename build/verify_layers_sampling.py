# 逐层 GDN mixer 独立验证: 抽样层 layer0/2/23/47
# 输入 = 引擎上层 mlp dump (保证上下文一致), CPU 复现本层 mixer, 对比引擎 gdn[layer]
import numpy as np, struct, os, time
os.chdir('D:/ninfer-hip-migrate/build')
exec(open('layer_bisect.py').read().split('if __name__')[0])
silu = lambda x: x/(1+np.exp(-x))
def cos(a,b):
    a=np.asarray(a,np.float64).ravel(); b=np.asarray(b,np.float64).ravel()
    return float(np.dot(a,b)/max(np.linalg.norm(a)*np.linalg.norm(b),1e-30))
def bf16_raw(data, shp):
    u=np.frombuffer(data,dtype='<u2').astype('<u4')
    return (u<<np.uint32(16)).view('<f4').reshape(*shp)
def deqmat(bk,rows):
    off,sh,fmt=obj_of(bk); bpb=BB[fmt]; deqfn=DEQF[fmt]; nblk=sh[1]//256; rb=nblk*bpb
    M=np.zeros((rows,sh[1]),np.float32)
    for r in range(rows):
        base=HDR+off+r*rb
        M[r]=np.concatenate([deqfn(data[base+bb*bpb:base+(bb+1)*bpb]) for bb in range(nblk)])
    return M
D=open('layers_clean.bin.bin','rb').read()
recs={}; pos=0
while pos+72<=len(D):
    h2=struct.unpack('<18i',D[pos:pos+72]); d,ll,tt=h2[15],h2[16],h2[17]
    tag=D[pos:pos+15].split(b'\0')[0].decode('ascii','replace')
    recs.setdefault((tag,ll),[]).append((d,tt,pos+72)); pos+=72+d*tt*2
def get(tag,ll,idx=0):
    d,tt,p=recs[(tag,ll)][idx]
    return bf16_raw(D[p:p+d*tt*2], (tt,d))
T=16; Dd,Hq,Hv=128,16,48; scale=1.0/np.sqrt(Dd)
def l2norm(xm): return xm/np.sqrt((xm*xm).sum(axis=-1,keepdims=True)+1e-6)

def gdn_layer_mixer(x, real_layer):
    """CPU 复现 real_layer 的 GDN mixer (x=[T,5120] 输入), 返回 mixer 输出."""
    # 1) rmsnorm(+1) -> h
    in_off,_,_=obj_of('text/layers/%d/input_norm'%real_layer)
    inw=read_bf16_obj(in_off,5120).astype(np.float64)
    inv=1.0/np.sqrt(np.mean(x**2,axis=1,keepdims=True)+1e-6)
    h=(x*inv*(1.0+inw)[None,:])
    # 2) 投影
    qW=deqmat('text/layers/%d/gdn/query'%real_layer,2048)
    kW=deqmat('text/layers/%d/gdn/key'%real_layer,2048)
    vW=deqmat('text/layers/%d/gdn/value'%real_layer,6144)
    zW=deqmat('text/layers/%d/gdn/z'%real_layer,6144)
    h32=h.astype(np.float32)
    q=h32@qW.T; k=h32@kW.T; v=h32@vW.T; z=h32@zW.T
    qkv=np.concatenate([q,k,v],axis=1).astype(np.float32)
    # 3) conv4+silu
    conv_off,conv_sh,_=obj_of('text/layers/%d/gdn/convolution'%real_layer)
    taps,ch=conv_sh[0],conv_sh[1]
    cu=np.frombuffer(data[HDR+conv_off:HDR+conv_off+taps*ch*2],dtype='<u2').astype('<u4')
    Wc=(cu<<np.uint32(16)).view('<f4').reshape(taps,ch)
    qkv_pad=np.zeros((T+taps-1,ch),np.float32); qkv_pad[taps-1:]=qkv
    co=np.zeros((T,ch),np.float32)
    for i in range(taps): co+=Wc[i][None,:]*qkv_pad[i:i+T]
    qkv_c=silu(co)
    qc_,kc_,vc_=qkv_c[:,:2048],qkv_c[:,2048:4096],qkv_c[:,4096:]
    # 4) gate g/beta
    ap_off,_,_=obj_of('text/layers/%d/gdn/a_projection'%real_layer)
    Wa=read_bf16_obj(ap_off,48*5120).reshape(48,5120).astype(np.float64)
    bp_off,_,_=obj_of('text/layers/%d/gdn/b_projection'%real_layer)
    Wb=read_bf16_obj(bp_off,48*5120).reshape(48,5120).astype(np.float64)
    a_off,_,_=obj_of('text/layers/%d/gdn/a_log'%real_layer); alog=read_f32_obj(a_off,48)
    d_off,_,_=obj_of('text/layers/%d/gdn/dt_bias'%real_layer); dtb=read_f32_obj(d_off,48)
    sp=lambda v: np.log1p(np.exp(-np.abs(v)))+np.maximum(v,0)
    h64=h.astype(np.float64)
    g_all=-np.exp(alog)*sp(h64@Wa.T+dtb)
    beta_all=1.0/(1.0+np.exp(-(h64@Wb.T)))
    # 5) scan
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
    # 6) gated_rmsnorm
    n_off,_,_=obj_of('text/layers/%d/gdn/norm'%real_layer); wn=read_bf16_obj(n_off,128).astype(np.float64)
    o3=o.reshape(T,Hv,Dd)
    inv7=1.0/np.sqrt((o3**2).mean(axis=2,keepdims=True)+1e-6)
    on_cpu=(o3*inv7*wn[None,None,:]*silu(z.reshape(T,Hv,Dd).astype(np.float64))).reshape(T,Hv*Dd)
    # 7) o_proj + residual
    outW=deqmat('text/layers/%d/gdn/output'%real_layer,5120)
    x_out=(x + on_cpu@outW.T).astype(np.float64)
    return x_out

# GDN 层真实 layer = gidx + gidx//3; 抽样 gidx 0,2,23,47
samples = [0, 2, 23, 47]
for gidx in samples:
    real = gidx + gidx//3
    # 输入: layer0 用 embed; 其他用引擎 mlp[real-1]
    if real == 0:
        x = get('embed',-1,0).astype(np.float64)
        src='embed'
    else:
        x = get('mlp', real-1, 0).astype(np.float64)
        src='mlp[%d]'%(real-1)
    t0=time.time()
    x_out = gdn_layer_mixer(x, real)
    eng = get('gdn', real, 0).astype(np.float64)
    c = cos(x_out, eng)
    print('gidx=%d real_layer=%d 输入=%s: CPU mixer vs 引擎 gdn[%d]: cos=%.8f (%.0fs) %s' %
          (gidx, real, src, real, c, time.time()-t0, 'OK' if c>0.999 else '**CHECK**'))