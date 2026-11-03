# 逐层验证 scan o / on / delta (同 run layer_all10, 每层 gdn_o/gdn_on/gdn_qkvz dumps)
import numpy as np, os
exec(open('gdn_chain_isolate.py').read().split('# 1) input_norm')[0])
def cos(a,b):
    a=np.asarray(a,np.float64).ravel(); b=np.asarray(b,np.float64).ravel()
    return float(np.dot(a,b)/max(np.linalg.norm(a)*np.linalg.norm(b),1e-30))
def silu(x): return x/(1+np.exp(-x))
Dd,Hq,Hv=128,16,48
real_attn={3,7,11,15,19,23,27,31,35,39,43,47,51,55,59,63}
gidx=0
for layer in range(64):
    if layer in real_attn: continue
    # 检查 dump 存在性
    if not os.path.exists(f'gdn_o_{gidx}.bin') or not os.path.exists(f'gdn_on_{gidx}.bin'):
        print(f'layer {layer} (gidx {gidx}): MISSING dumps'); gidx+=1; continue
    qc=bf(f'gdn_q_{gidx}_s1.bin').astype(np.float64).reshape(Hq,Dd)
    kc=bf(f'gdn_k_{gidx}_s1.bin').astype(np.float64).reshape(Hq,Dd)
    vc=bf(f'gdn_v_{gidx}_s1.bin').astype(np.float64).reshape(Hv,Dd)
    zc=bf(f'gdn_z_{gidx}_s1.bin').astype(np.float64).reshape(Hv,Dd)
    g=np.fromfile(f'gdn_g_{gidx}_s1.bin',dtype='<f4').astype(np.float64)
    bta=np.fromfile(f'gdn_beta_{gidx}_s1.bin',dtype='<f4').astype(np.float64)
    st=np.fromfile(f'gdn_state_in_{gidx}_s1.bin',dtype='<f4').reshape(Hv,Dd,Dd).astype(np.float64)
    def l2norm(xm): return xm/np.sqrt((xm*xm).sum(axis=-1,keepdims=True)+1e-6)
    kn=l2norm(kc); qn=l2norm(qc)
    scale=1.0/np.sqrt(Dd)
    o=np.zeros((Hv,Dd),np.float64)
    for vh in range(Hv):
        qh=vh//3
        alpha=float(np.exp(g[vh])); bv=float(bta[vh])
        partial=st[vh]@kn[qh]
        delta=bv*(vc[vh]-alpha*partial)
        o[vh]=(alpha*st[vh]+np.outer(delta,kn[qh]))@qn[qh]*scale
    eng_o=bf(f'gdn_o_{gidx}.bin').astype(np.float32)
    co=cos(o,eng_o)
    # on
    n_off,_,_=obj_of(f'text/layers/{layer}/gdn/norm')
    normw=read_bf16_obj(n_off,Dd)
    inv2=1.0/np.sqrt(np.mean(o.astype(np.float64)**2,axis=1,keepdims=True)+1e-6)
    on=(o*inv2*normw[None,:]*silu(zc)).ravel().astype(np.float32)
    eng_on=bf(f'gdn_on_{gidx}.bin').astype(np.float32)
    con=cos(on,eng_on)
    flag=''
    if co<0.99 or con<0.99: flag='  <<< DIVERGE'
    print(f'layer {layer:2d} (gidx {gidx:2d}): scan-o cos={co:.6f} | on cos={con:.6f}{flag}')
    if flag:
        print(f'    |o|cpu={np.linalg.norm(o):.4f} |o|eng={np.linalg.norm(eng_o):.4f} |on|cpu={np.linalg.norm(on):.4f} |on|eng={np.linalg.norm(eng_on):.4f}')
        break
    gidx+=1