# prefill T=1 逐层 CPU 复算（正确层映射）
# gdn-in -> gidx; attn-in -> fidx; gdn/attn/mlp -> real layer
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

real_attn={3,7,11,15,19,23,27,31,35,39,43,47,51,55,59,63}
gidx=0; fidx=0
x=get_all('embed',-1)[0][0].astype(np.float32)
print('embed norm:', np.linalg.norm(x))
ok=True
for layer in range(64):
    if layer in real_attn:
        # attn-in fidx; attn/mlp real layer
        eng_attn=get_all('attn',layer)[0][0].astype(np.float32)
        eng_mlp=get_all('mlp',layer)[0][0].astype(np.float32)
        ai=get_all('attn-in',fidx)[0][0].astype(np.float32)
        chain=cos(x,ai)
        cpu_mlp=ffn_cpu(eng_attn,layer)
        cm=cos(cpu_mlp,eng_mlp)
        print(f'layer {layer:2d} (fidx{fidx}): chain={chain:.7f} | ffn cos={cm:.6f}{"  <<< DIVERGE" if cm<0.99 else ""}')
        if cm<0.99:
            ok=False; print('  STOP at attn', layer); break
        fidx+=1
        x=cpu_mlp
        continue
    eng_gdn=get_all('gdn',layer)[0][0].astype(np.float32)
    eng_mlp=get_all('mlp',layer)[0][0].astype(np.float32)
    gi=get_all('gdn-in',gidx)[0][0].astype(np.float32)
    chain=cos(x,gi)
    cpu_gdn=gdn_forward_cpu(x,layer)
    cg=cos(cpu_gdn,eng_gdn)
    cpu_mlp=ffn_cpu(cpu_gdn,layer)
    cm=cos(cpu_mlp,eng_mlp)
    flag=''
    if cg<0.99 or cm<0.99: flag='  <<< DIVERGE'
    print(f'layer {layer:2d} (gidx{gidx}): chain={chain:.7f} | gdn={cg:.6f} | ffn={cm:.6f}{flag}')
    if flag:
        ok=False; print('  STOP at layer', layer); break
    gidx+=1
    x=cpu_mlp
print('\nPREFILL FULL CHAIN:', 'PASS' if ok else 'DIVERGED')