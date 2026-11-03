# prefill T=1 完整逐层 CPU 复算（layer_all11, 1 次 prefill 无 decode）
# gdn_forward_cpu = layer_bisect 的 T=1 state=0 GDN 前向
# attention T=1: 自己实现 (1 key = 自己, 无 cache)
import numpy as np, struct

exec(open('layer_bisect.py').read().split('if __name__')[0])
exec(open('gdn_chain_isolate.py').read().split('# 1) input_norm')[0])

D=open('layer_all11.bin','rb').read()
def get_all(tag,l):
    pos=0; out=[]
    while pos+72<=len(D):
        h2=struct.unpack('<18i',D[pos:pos+72]); d,ll,tt=h2[15],h2[16],h2[17]
        t2=D[pos:pos+15].split(b'\0')[0].decode('ascii','replace')
        if t2==tag and ll==l:
            u=np.frombuffer(D[pos+72:pos+72+d*tt*2],dtype='<u2').astype('<u4')
            out.append((u<<np.uint32(16)).view('<f4').reshape(tt,d))
        pos+=72+d*tt*2
    return out
def cos(a,b):
    a=np.asarray(a,np.float64).ravel(); b=np.asarray(b,np.float64).ravel()
    return float(np.dot(a,b)/max(np.linalg.norm(a)*np.linalg.norm(b),1e-30))
def silu(x): return x/(1+np.exp(-x))

def attn_cpu(x1, layer):
    """T=1 attention: h -> q/gate/k/v -> rmsnorm(q/k) -> rope(0) -> attn(1 key self) -> gate*a -> o_proj -> +x"""
    k=5120
    in_off,in_sh,_=obj_of(f'text/layers/{layer}/input_norm')
    inw=read_bf16_obj(in_off,k)
    inv=1.0/np.sqrt(np.mean(x1.astype(np.float64)**2)+1e-6)
    h=(x1.astype(np.float32)*float(inv)*(inw+1.0)).astype(np.float32)
    def proj(bk,rows):
        off,sh,fmt=obj_of(bk)
        return matmul_quant(off,rows,k,fmt,h)
    q=proj(f'text/layers/{layer}/attention/query',6144).reshape(24,256)
    gate=proj(f'text/layers/{layer}/attention/gate',6144).reshape(24,256)
    kkv=proj(f'text/layers/{layer}/attention/key',1024).reshape(4,256)
    vv=proj(f'text/layers/{layer}/attention/value',1024).reshape(4,256)
    # rmsnorm q/k (用 engine 的 norm 权重)
    qnoff,_,_=obj_of(f'text/layers/{layer}/attention/query_norm')
    knoff,_,_=obj_of(f'text/layers/{layer}/attention/key_norm')
    qnw=read_bf16_obj(qnoff,256); knw=read_bf16_obj(knoff,256)
    def rmsnorm_h(h_,w):
        return h_/np.sqrt(np.mean(h_.astype(np.float64)**2)+1e-6)*(w+1.0)
    qn=np.array([rmsnorm_h(q[i],qnw) for i in range(24)])
    kn=np.array([rmsnorm_h(kkv[i],knw) for i in range(4)])
    # rope(pos0) = 单位 (忽略, pos=0 无旋转)
    # attn: 1 key (自己), softmax(q@k/sqrt(d)) * v
    scale=1.0/np.sqrt(256)
    a=np.zeros((24,256),np.float32)
    for qh in range(24):
        kh=qh//(24//4)
        s=qh_dot=float(qn[qh]@kn[kh])*scale
        # softmax single -> 1.0
        a[qh]=vv[kh]
    # gate * a
    out=a*silu(gate)
    out_off,out_sh,out_fmt=obj_of(f'text/layers/{layer}/attention/output')
    delta=matmul_quant(out_off,out_sh[0],6144,out_fmt,out.ravel())
    return (x1.astype(np.float32)+delta).astype(np.float32)

# 检查 attention 绑定名
try:
    off,sh,fmt=obj_of('text/layers/3/attention/query')
    print('attn query:', sh, fmt)
    off,sh,fmt=obj_of('text/layers/3/attention/key_value')
    print('attn key_value:', sh, fmt)
    off,sh,fmt=obj_of('text/layers/3/attention/value')
    print('attn value:', sh, fmt)
except Exception as e:
    print('attn bind lookup err:', e)

emb=get_all('embed',-1)[0][0].astype(np.float32)
print('embed norm:', np.linalg.norm(emb))
real_attn={3,7,11,15,19,23,27,31,35,39,43,47,51,55,59,63}
x=emb.copy()
for layer in range(64):
    if layer in real_attn:
        eng_attn=get_all('attn',layer)[0][0].astype(np.float32)
        eng_mlp=get_all('mlp',layer)[0][0].astype(np.float32)
        cpu_attn=attn_cpu(x,layer)
        ca=cos(cpu_attn,eng_attn)
        cpu_mlp=ffn_cpu(cpu_attn,layer)
        cm=cos(cpu_mlp,eng_mlp)
        print(f'layer {layer:2d} (ATTN): attn cos={ca:.6f} | ffn cos={cm:.6f}{"  <<< DIVERGE" if ca<0.99 or cm<0.99 else ""}')
        if ca<0.99 or cm<0.99: break
        x=cpu_mlp
        continue
    eng_gdn=get_all('gdn',layer)[0][0].astype(np.float32)
    eng_mlp=get_all('mlp',layer)[0][0].astype(np.float32)
    cpu_gdn=gdn_forward_cpu(x,layer)
    cg=cos(cpu_gdn,eng_gdn)
    cpu_mlp=ffn_cpu(cpu_gdn,layer)
    cm=cos(cpu_mlp,eng_mlp)
    flag=''
    if cg<0.99 or cm<0.99: flag='  <<< DIVERGE'
    print(f'layer {layer:2d}: gdn cos={cg:.6f} | ffn cos={cm:.6f}{flag}')
    if flag: break
    x=cpu_mlp