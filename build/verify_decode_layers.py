# 逐层验证 decode step1: CPU 复现每层 GDN mixer, 对比引擎 gdn_x_after_%d.bin
# 输入: 上一层引擎输出 (layer0 输入=embed? 用 gdn_x_after_0.bin 反推 x_in 或用 embed)
# 每层需要: x_in(上一层输出), conv_state_in_gidx_s1, state_in_gidx_s1
# GDN 层 gidx -> real layer = gidx + gidx//3; attn 层(3,7,...,63) 跳过
import numpy as np, os, time
os.chdir('D:/ninfer-hip-migrate/build')
exec(open('layer_bisect.py').read().split('if __name__')[0])
silu=lambda x: x/(1+np.exp(-x))
def cos(a,b):
    a=np.asarray(a,np.float64).ravel(); b=np.asarray(b,np.float64).ravel()
    return float(np.dot(a,b)/max(np.linalg.norm(a)*np.linalg.norm(b),1e-30))
def bf16_raw(data, shp):
    u=np.frombuffer(data,dtype='<u2').astype('<u4')
    return (u<<np.uint32(16)).view('<f4').reshape(*shp)
def bf16_file(name, shp): return bf16_raw(open(name,'rb').read(), shp)
def deqmat(bk,rows):
    off,sh,fmt=obj_of(bk); bpb=BB[fmt]; deqfn=DEQF[fmt]; nblk=sh[1]//256; rb=nblk*bpb
    M=np.zeros((rows,sh[1]),np.float32)
    for r in range(rows):
        base=HDR+off+r*rb
        M[r]=np.concatenate([deqfn(data[base+bb*bpb:base+(bb+1)*bpb]) for bb in range(nblk)])
    return M
Dd,Hq,Hv=128,16,48; scale=1.0/np.sqrt(Dd)
def l2norm(xm): return xm/np.sqrt((xm*xm).sum(axis=-1,keepdims=True)+1e-6)

def gdn_mixer_decode(x, gidx):
    """CPU 复现 decode 单步 gidx 的 GDN mixer. x=[1,5120] 输入. 返回 mixer 输出 x_out."""
    real = gidx + gidx//3
    # rmsnorm(+1) -> h
    in_off,_,_=obj_of('text/layers/%d/input_norm'%real)
    inw=read_bf16_obj(in_off,5120).astype(np.float64)
    inv=1.0/np.sqrt(np.mean(x**2,axis=1,keepdims=True)+1e-6)
    h=(x*inv*(1.0+inw)[None,:])
    # g/beta (CPU 重算)
    ap_off,_,_=obj_of('text/layers/%d/gdn/a_projection'%real)
    Wa=read_bf16_obj(ap_off,48*5120).reshape(48,5120).astype(np.float64)
    bp_off,_,_=obj_of('text/layers/%d/gdn/b_projection'%real)
    Wb=read_bf16_obj(bp_off,48*5120).reshape(48,5120).astype(np.float64)
    a_off,_,_=obj_of('text/layers/%d/gdn/a_log'%real); alog=read_f32_obj(a_off,48)
    d_off,_,_=obj_of('text/layers/%d/gdn/dt_bias'%real); dtb=read_f32_obj(d_off,48)
    sp=lambda v: np.log1p(np.exp(-np.abs(v)))+np.maximum(v,0)
    h64=h.astype(np.float64)
    g_all=-np.exp(alog)*sp(h64@Wa.T+dtb)
    beta_all=1.0/(1.0+np.exp(-(h64@Wb.T)))
    # 投影
    qW=deqmat('text/layers/%d/gdn/query'%real,2048)
    kW=deqmat('text/layers/%d/gdn/key'%real,2048)
    vW=deqmat('text/layers/%d/gdn/value'%real,6144)
    zW=deqmat('text/layers/%d/gdn/z'%real,6144)
    h32=h.astype(np.float32)
    q=h32@qW.T; k=h32@kW.T; v=h32@vW.T; z=h32@zW.T
    qkv=np.concatenate([q,k,v],axis=1)
    # conv (引擎 padding)
    csi=bf16_file('conv_state_in_%d_s1.bin'%gidx,(3,10240)).astype(np.float32)
    conv_off,conv_sh,_=obj_of('text/layers/%d/gdn/convolution'%real)
    taps,ch=conv_sh[0],conv_sh[1]
    cu=np.frombuffer(data[HDR+conv_off:HDR+conv_off+taps*ch*2],dtype='<u2').astype('<u4')
    Wc=(cu<<np.uint32(16)).view('<f4').reshape(taps,ch)
    allq=np.concatenate([csi,qkv.astype(np.float32)],axis=0)
    co=np.zeros((1,ch),np.float32)
    for i in range(taps): co+=Wc[i][None,:]*allq[i:i+1]
    qkv_c=silu(co)
    qc_,kc_,vc_=qkv_c[:,:2048],qkv_c[:,2048:4096],qkv_c[:,4096:]
    # scan (引擎 state)
    st0=np.fromfile('gdn_state_in_%d_s1.bin'%gidx,dtype='<f4').reshape(48,128,128).astype(np.float64) if os.path.exists('gdn_state_in_%d_s1.bin'%gidx) else np.zeros((48,128,128))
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
    # gated_rmsnorm
    n_off,_,_=obj_of('text/layers/%d/gdn/norm'%real); wn=read_bf16_obj(n_off,128).astype(np.float64)
    o3=o.reshape(1,Hv,Dd)
    inv7=1.0/np.sqrt((o3**2).mean(axis=2,keepdims=True)+1e-6)
    on_cpu=(o3*inv7*wn[None,None,:]*silu(z.reshape(1,Hv,Dd).astype(np.float64))).reshape(1,Hv*Dd)
    # o_proj + residual
    outW=deqmat('text/layers/%d/gdn/output'%real,5120)
    x_out=(x + on_cpu@outW.T).astype(np.float64)
    return x_out

# 从 layer0 开始: layer0 输入 x = ? 
# gdn_x_after_0.bin 是 layer0 输出. 需要 layer0 的输入 x_in.
# 从 gdn_x_after_0.bin 反推: x_in = x_after - on@outW. 但更简单: decode 输入 = embed(16395)
# 用引擎 dump: gdn_x_after_0.bin - on@outW = x_in. 或直接: decode 输入在 layers dump?
# 先找: embed(16395) 的 CPU 计算 (token_embd 权重)
# 简单方案: layer0 输入用 x_in0 = x_after0 - on0@outW0 (已算过 norm=1.088)
# 但逐层只需要 x: layer1 输入 = layer0 输出(引擎 gdn_x_after_0.bin)
# 逐层循环: x_next = gdn_x_after_{gidx}.bin (引擎) 传给下一层; CPU 复现本层 mixer 对比引擎 x_after
print('逐层验证 decode step1 GDN 层 (对比引擎 gdn_x_after_%d_s1):')
print('(注: 用引擎 gdn_x_after_%d.bin 作为下一层输入; 只验证 GDN 层 mixer)')
# gdn_x_after_%d.bin 是 GDN_STATE_PROBE dump (decode 每层 o_proj 后)
# 检查存在
import glob
files=glob.glob('gdn_x_after_*.bin')
print('gdn_x_after_*.bin 文件数:', len(files))
# 从 layer0 开始验证 (layer0 输出 vs CPU)
# layer0 输入 x: 用 embed? 引擎 x_in 未知. 直接从 layer0 验证 on/scan 开始
# 简化: 验证每层的 "mixer 贡献" on@outW: CPU on@outW vs 引擎 (x_after_{gidx} - x_in)
# x_in = x_after_{gidx-1} (若上一层 GDN) 或 attn 输出 (若上一层 attn)
# 太复杂, 直接从 layer0 验证 scan (已过) 然后 layer1,2 用引擎输入
x_in = None
for gidx in range(0, 48):
    f_after='gdn_x_after_%d.bin'%gidx
    if not os.path.exists(f_after): continue
    eng_out=bf16_file(f_after,(1,5120)).astype(np.float64)
    # 输入: 上一层 GDN 输出 (gidx-1) 或 attn 层输出
    if gidx==0:
        # layer0 输入 = decode embed(16395). 从 eng_out - on@outW 反推不可靠, 跳过输入验证
        # 直接用引擎的 layer0 输出作为 layer1 输入, layer0 本身验证 scan(已单独过)
        x_in_eng = eng_out  # placeholder, 实际 layer0 输入是 embed
        # layer0 输入 x 从 x_after - on@outW 得到
        # 重新算 layer0 的 on@outW (上面已算过 cos 0.999998)
        print('gidx=%2d: (layer0 已在单独验证中通过)' % gidx)
    else:
        # 输入 = 上一 GDN 层输出 (引擎)
        prev = gidx-1
        # 但若 gidx-1 后隔了 attn? GDN 层连续 0,1,2 然后 3(attn),4,5,6,7(attn)...
        # 真实: gidx 3 对应 real 4? gidx3->real3? 不对, gidx=3 -> real=4 (layer_types[4]=gdn)
        # 连续 GDN 层: gidx 0,1,2 (real 0,1,2), gidx 3 (real 4), 4(5), 5(6), 6(8)...
        # 层间输入: 上一层 mixer 输出. 若上一 real 是 attn, 输入来自 attn 输出(无 dump)
        # 只验证连续 GDN: gidx 0->1->2 (real 0,1,2)
        # gidx=1: 输入 = real0 输出 = gdn_x_after_0.bin
        if gidx<=2:
            x_in=bf16_file('gdn_x_after_%d.bin'%(gidx-1),(1,5120)).astype(np.float64)
            x_out=gdn_mixer_decode(x_in, gidx)
            c=cos(x_out, eng_out)
            print('gidx=%2d real=%2d: CPU mixer vs 引擎: cos=%.8f %s' % (gidx, gidx+gidx//3, c, 'OK' if c>0.999 else '**CHECK**'))
        else:
            print('gidx=%2d: (需要 attn 层输入, 跳过)' % gidx)