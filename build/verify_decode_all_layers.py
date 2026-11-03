# 逐层验证 decode step1: CPU 复现每层 GDN mixer vs 引擎
# layer0 输入 = embed-d; 后续层输入 = 引擎上一层 mlp[prev] (GDN 层) 或 attn 层跳过
import numpy as np, os
os.chdir('D:/ninfer-hip-migrate/build')
exec(open('layer_bisect.py').read().split('if __name__')[0])
silu=lambda x: x/(1+np.exp(-x))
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
Dd,Hq,Hv=128,16,48; scale=1.0/np.sqrt(Dd)
def l2norm(xm): return xm/np.sqrt((xm*xm).sum(axis=-1,keepdims=True)+1e-6)
D=open('layers_dec.bin.bin','rb').read()
recs={}; pos=0
while pos+72<=len(D):
    h2=struct.unpack('<18i',D[pos:pos+72]); d,ll,tt=h2[15],h2[16],h2[17]
    tag=D[pos:pos+15].split(b'\0')[0].decode('ascii','replace')
    recs.setdefault((tag,ll),[]).append((d,tt,pos+72)); pos+=72+d*tt*2
def get(tag,ll,idx=0):
    d,tt,p=recs[(tag,ll)][idx]
    return bf16_raw(D[p:p+d*tt*2], (tt,d))
def get_dec(tag,ll):
    for d,tt,p in recs[(tag,ll)]:
        if tt==1: return bf16_raw(D[p:p+d*tt*2],(1,d))
    return None
# 引擎 mixer 输出 dump: gdn_x_after_%d.bin 是 o_proj 后 (GDN_STATE_PROBE)
# 但 mixer 输出 = 输入 + on@outW, 与 gdn[real] 记录等价
def gdn_mixer_decode(x, gidx):
    real=gidx+gidx//3
    in_off,_,_=obj_of('text/layers/%d/input_norm'%real); inw=read_bf16_obj(in_off,5120).astype(np.float64)
    inv=1.0/np.sqrt(np.mean(x**2,axis=1,keepdims=True)+1e-6)
    h=(x*inv*(1.0+inw)[None,:])
    ap_off,_,_=obj_of('text/layers/%d/gdn/a_projection'%real); Wa=read_bf16_obj(ap_off,48*5120).reshape(48,5120).astype(np.float64)
    bp_off,_,_=obj_of('text/layers/%d/gdn/b_projection'%real); Wb=read_bf16_obj(bp_off,48*5120).reshape(48,5120).astype(np.float64)
    a_off,_,_=obj_of('text/layers/%d/gdn/a_log'%real); alog=read_f32_obj(a_off,48)
    d_off,_,_=obj_of('text/layers/%d/gdn/dt_bias'%real); dtb=read_f32_obj(d_off,48)
    sp=lambda v: np.log1p(np.exp(-np.abs(v)))+np.maximum(v,0)
    h64=h.astype(np.float64)
    g_all=-np.exp(alog)*sp(h64@Wa.T+dtb)
    beta_all=1.0/(1.0+np.exp(-(h64@Wb.T)))
    qW=deqmat('text/layers/%d/gdn/query'%real,2048); kW=deqmat('text/layers/%d/gdn/key'%real,2048)
    vW=deqmat('text/layers/%d/gdn/value'%real,6144); zW=deqmat('text/layers/%d/gdn/z'%real,6144)
    h32=h.astype(np.float32)
    q=h32@qW.T; k=h32@kW.T; v=h32@vW.T; z=h32@zW.T
    qkv=np.concatenate([q,k,v],axis=1)
    csi=np.fromfile('conv_state_in_%d_s1.bin'%gidx,dtype='<u2').astype('<u4')
    csi=(csi<<np.uint32(16)).view('<f4').reshape(3,10240).astype(np.float32)
    conv_off,conv_sh,_=obj_of('text/layers/%d/gdn/convolution'%real)
    taps,ch=conv_sh[0],conv_sh[1]
    cu=np.frombuffer(data[HDR+conv_off:HDR+conv_off+taps*ch*2],dtype='<u2').astype('<u4')
    Wc=(cu<<np.uint32(16)).view('<f4').reshape(taps,ch)
    allq=np.concatenate([csi,qkv.astype(np.float32)],axis=0)
    co=np.zeros((1,ch),np.float32)
    for i in range(taps): co+=Wc[i][None,:]*allq[i:i+1]
    qkv_c=silu(co)
    qc_,kc_,vc_=qkv_c[:,:2048],qkv_c[:,2048:4096],qkv_c[:,4096:]
    st0=np.fromfile('gdn_state_in_%d_s1.bin'%gidx,dtype='<f4').reshape(48,128,128).astype(np.float64)
    qm=qc_.reshape(1,Hq,Dd); km=kc_.reshape(1,Hq,Dd); vm=vc_.reshape(1,Hv,Dd)
    kn=l2norm(km); qn=l2norm(qm)
    o=np.zeros((1,Hv,Dd),np.float64); st=st0.copy()
    for vh in range(Hv):
        qh=vh//(Hv//Hq)
        alpha=float(np.exp(g_all[0,vh])); bv=float(beta_all[0,vh])
        partial=st[vh]@kn[0,qh]
        delta=bv*(vm[0,vh]-alpha*partial)
        st[vh]=alpha*st[vh]+np.outer(delta,kn[0,qh])
        o[0,vh]=(st[vh]@qn[0,qh])*scale
    n_off,_,_=obj_of('text/layers/%d/gdn/norm'%real); wn=read_bf16_obj(n_off,128).astype(np.float64)
    o3=o.reshape(1,Hv,Dd)
    inv7=1.0/np.sqrt((o3**2).mean(axis=2,keepdims=True)+1e-6)
    on_cpu=(o3*inv7*wn[None,None,:]*silu(z.reshape(1,Hv,Dd).astype(np.float64))).reshape(1,Hv*Dd)
    outW=deqmat('text/layers/%d/gdn/output'%real,5120)
    x_out=(x + on_cpu@outW.T).astype(np.float64)
    return x_out

# 逐层: GDN 层 gidx 0..47. 输入: layer0=embed-d; 其他=引擎上一层 mlp[real-1]
print('逐层验证 decode step1 GDN mixer (CPU vs 引擎 gdn_x_after_%d_s1):')
fail=0
for gidx in range(48):
    real=gidx+gidx//3
    # 引擎该层 mixer 输出: gdn_x_after_%d.bin (GDN_STATE_PROBE o_proj 后) 或 layers gdn[real]
    eng_g=get_dec('gdn', real)
    if eng_g is None: continue
    eng_g=eng_g.astype(np.float64)
    # 输入: layer0=embed-d; else 上层输出 = mlp[real-1]
    if gidx==0:
        x_in=get_dec('embed-d',-1).astype(np.float64)
        src='embed-d'
    else:
        prev_mlp=get_dec('mlp', real-1)
        if prev_mlp is None:
            print('gidx=%2d real=%2d: 缺 mlp[%d] 输入, 跳过' % (gidx,real,real-1))
            continue
        x_in=prev_mlp.astype(np.float64)
        src='mlp[%d]'%(real-1)
    x_out=gdn_mixer_decode(x_in, gidx)
    c=cos(x_out, eng_g)
    ok=c>0.999
    if not ok: fail+=1
    print('gidx=%2d real=%2d 输入=%s: cos=%.8f %s' % (gidx, real, src, c, 'OK' if ok else '**FAIL**'))
print()
print('decode step1 GDN 层全验证: %s' % ('全部通过 ✅' if fail==0 else '%d 层失败 ❌'%fail))
