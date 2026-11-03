# CPU token0 全链（64 层）：embed -> 每层 GDN/attn -> final_hidden -> lm_head
# 向量化 dequant 权重矩阵，numpy 矩阵乘；token0 每层 state/conv=0（prefill 首 token）
# 对比：引擎 layer_s8.bin 的 gdn-in/gdn/mlp dump（首 token）+ final_hidden + prefill_logits
import numpy as np, struct, os, time, sys
os.chdir('D:/ninfer-hip-migrate/build')
sys.setrecursionlimit(10000)
if not os.path.exists('layers_fix.bin') or os.path.getmtime('layers_fix.bin') < os.path.getmtime('layer_s8.bin'):
    import shutil; shutil.copyfile('layer_s8.bin','layers_fix.bin')
exec(open('layer_bisect.py').read().split('if __name__')[0])
silu = lambda x: x/(1+np.exp(-x))
attn = {3,7,11,15,19,23,27,31,35,39,43,47,51,55,59,63}
def cos(a,b):
    a=np.asarray(a,np.float64).ravel(); b=np.asarray(b,np.float64).ravel()
    return float(np.dot(a,b)/max(np.linalg.norm(a)*np.linalg.norm(b),1e-30))
def get0(tag, l, idx=0):
    items = RECS_LIST[(tag, l)]
    d, tt, p = items[idx]
    u = np.frombuffer(D[p:p+d*tt*2], dtype='<u2').astype('<u4')
    return (u << np.uint32(16)).view('<f4').reshape(d, tt).T  # [T, dim]

# 完整记录索引（保留第一条=prefill）
RECS_LIST = {}
pos = 0
while pos + 72 <= len(D):
    h2 = struct.unpack('<18i', D[pos:pos+72]); d, ll, tt = h2[15], h2[16], h2[17]
    tag = D[pos:pos+15].split(b'\0')[0].decode('ascii', 'replace')
    RECS_LIST.setdefault((tag, ll), []).append((d, tt, pos+72))
    pos += 72 + d*tt*2

def dw(bk, rows):
    """向量化反量化整个矩阵 [rows,k]."""
    off,sh,fmt = obj_of(bk)
    bpb=BB[fmt]; deqfn=DEQF[fmt]; nblk=sh[1]//256; rb=nblk*bpb
    M=np.zeros((rows,sh[1]),np.float32)
    for r in range(rows):
        base=HDR+off+r*rb
        M[r]=np.concatenate([deqfn(data[base+bb*bpb:base+(bb+1)*bpb]) for bb in range(nblk)])
    return M

# 权重缓存
Wcache = {}
def getW(bk, rows):
    if bk not in Wcache:
        Wcache[bk] = dw(bk, rows)
    return Wcache[bk]

def gdn_delta_cpu(x, layer, gidx):
    """x [5120] token0; GDN mixer delta（含残差）; conv/state=0 for token0."""
    k = 5120
    in_off,_,_ = obj_of(f'text/layers/{layer}/input_norm'); inw = read_bf16_obj(in_off, k)
    inv = float(1.0/np.sqrt(np.mean(x.astype(np.float64)**2)+1e-6))
    h = (x.astype(np.float32)*inv*(inw+1.0)).astype(np.float32)
    q = h @ getW(f'text/layers/{layer}/gdn/query',2048).T
    kk = h @ getW(f'text/layers/{layer}/gdn/key',2048).T
    v = h @ getW(f'text/layers/{layer}/gdn/value',6144).T
    z = h @ getW(f'text/layers/{layer}/gdn/z',6144).T
    # conv: token0, state=0 -> silu(Wc[3]*qkv)
    conv_off,conv_sh,_ = obj_of(f'text/layers/{layer}/gdn/convolution')
    taps,ch = conv_sh[0],conv_sh[1]
    cu = np.frombuffer(data[HDR+conv_off:HDR+conv_off+taps*ch*2],dtype='<u2').astype('<u4')
    Wc = (cu<<np.uint32(16)).view('<f4').reshape(taps,ch)
    qkv = np.concatenate([q,kk,v])
    qkv_c = silu((Wc[3].astype(np.float64)*qkv.astype(np.float64)).astype(np.float32)).astype(np.float32)
    qc,kc,vc = qkv_c[:2048],qkv_c[2048:4096],qkv_c[4096:]
    # g/beta
    ap_off,_,_ = obj_of(f'text/layers/{layer}/gdn/a_projection'); Wa = read_bf16_obj(ap_off,48*5120).reshape(48,5120)
    bp_off,_,_ = obj_of(f'text/layers/{layer}/gdn/b_projection'); Wb = read_bf16_obj(bp_off,48*5120).reshape(48,5120)
    a_off,_,_ = obj_of(f'text/layers/{layer}/gdn/a_log'); alog = read_f32_obj(a_off,48)
    d_off,_,_ = obj_of(f'text/layers/{layer}/gdn/dt_bias'); dtb = read_f32_obj(d_off,48)
    def softplus(v): return np.log1p(np.exp(-np.abs(v)))+np.maximum(v,0)
    x_gated = x.astype(np.float64)*(inw.astype(np.float64)+1.0)
    g = -np.exp(alog)*softplus((Wa.astype(np.float64)@x_gated)*inv+dtb)
    beta = 1.0/(1.0+np.exp(-(Wb.astype(np.float64)@x_gated)*inv))
    # scan token0 (state=0): o = outer(beta*v,kn)@qn / sqrt(128)
    Dd,Hq,Hv = 128,16,48
    qm = qc.reshape(Hq,Dd); km = kc.reshape(Hq,Dd); vm = vc.reshape(Hv,Dd)
    def l2norm(xm): return xm/np.sqrt((xm*xm).sum(axis=-1,keepdims=True)+1e-6)
    kn = l2norm(km.astype(np.float64)); qn = l2norm(qm.astype(np.float64))
    scale = 1.0/np.sqrt(Dd)
    o = np.zeros((Hv,Dd), np.float64)
    for vh in range(Hv):
        qh = vh//(Hv//Hq)
        alpha = float(np.exp(g[vh])); bv = float(beta[vh])
        state = np.outer(bv*vm[vh].astype(np.float64), kn[qh])
        o[vh] = (state @ qn[qh])*scale
    n_off,_,_ = obj_of(f'text/layers/{layer}/gdn/norm'); normw = read_bf16_obj(n_off,Dd)
    inv2 = 1.0/np.sqrt(np.mean(o**2,axis=1,keepdims=True)+1e-6)
    on = (o*inv2*normw[None,:].astype(np.float64)*silu(z.reshape(Hv,Dd).astype(np.float64))).astype(np.float32).ravel()
    out_off,out_sh,out_fmt = obj_of(f'text/layers/{layer}/gdn/output')
    delta = on @ getW(f'text/layers/{layer}/gdn/output', out_sh[0]).T
    return x.astype(np.float32)+delta.astype(np.float32)

def ffn_cpu_fast(x1, layer):
    k = 5120
    pan_off,_,_ = obj_of(f'text/layers/{layer}/post_attention_norm'); pan = read_bf16_obj(pan_off,k)
    inv = float(1.0/np.sqrt(np.mean(x1.astype(np.float64)**2)+1e-6))
    h = x1.astype(np.float32)*inv*(pan+1.0)
    gu_off,gu_sh,gu_fmt = obj_of(f'text/layers/{layer}/mlp/gate')
    up_off,up_sh,up_fmt = obj_of(f'text/layers/{layer}/mlp/up')
    dw_off,dw_sh,dw_fmt = obj_of(f'text/layers/{layer}/mlp/down')
    n = gu_sh[0]
    gate = h @ getW(f'text/layers/{layer}/mlp/gate', n).T
    up = h @ getW(f'text/layers/{layer}/mlp/up', n).T
    act = silu(gate)*up
    down = act @ getW(f'text/layers/{layer}/mlp/down', 5120).T
    return x1.astype(np.float32)+down.astype(np.float32)

# 逐层验证：用引擎每层 gdn-in 作为输入，CPU 算 GDN+FFN，对比引擎 mlp 输出
print('=== token0 CPU 单层验证（用引擎 gdn-in 输入, 对比引擎 gdn/mlp 输出）===')
gidx = 0; worst_gdn = 1.0; worst_mlp = 1.0
for layer in range(64):
    if layer in attn:
        # attn 已验证；用引擎 attn 输出继续
        eng_out = get0('mlp', layer)[0]
        continue
    x_eng_in = get0('gdn-in', gidx).astype(np.float32)  # [T=112, 5120] 用 token0
    x0 = x_eng_in[0]
    x_gdn = gdn_delta_cpu(x0, layer, gidx)
    eng_gdn = get0('gdn', layer)[0].astype(np.float32)
    c1 = cos(x_gdn, eng_gdn)
    if c1 < worst_gdn: worst_gdn = c1
    x_mlp = ffn_cpu_fast(x_gdn, layer)
    eng_mlp = get0('mlp', layer)[0].astype(np.float32)
    c2 = cos(x_mlp, eng_mlp)
    if c2 < worst_mlp: worst_mlp = c2
    if c1 < 0.99 or c2 < 0.99:
        print(f'  layer {layer} (gidx {gidx}) GDN={c1:.6f} MLP={c2:.6f}  <== DIVERGE')
    gidx += 1
print('worst GDN cos: %.6f  worst MLP cos: %.6f' % (worst_gdn, worst_mlp))