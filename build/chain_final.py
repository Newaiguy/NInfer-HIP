import sys; exec(open('layer_bisect.py').read().split('if __name__')[0])
import struct, numpy as np
D=open('layers_fix.bin','rb').read()
def recs(tag):
    pos=0; out={}
    while pos+72<=len(D):
        h2=struct.unpack('<18i',D[pos:pos+72]); d,ll,tt=h2[15],h2[16],h2[17]
        t=D[pos:pos+15].split(b'\0')[0].decode('ascii','replace')
        if t==tag:
            u=np.frombuffer(D[pos+72:pos+72+d*tt*2],dtype='<u2').astype('<u4')
            out[ll]=(u<<np.uint32(16)).view('<f4')
        pos+=72+d*tt*2
    return out
mlp=recs('mlp'); attnin=recs('attn-in'); attn=recs('attn')
emb=recs('embed')[-1].reshape(16,5120)
attn_layers={3,7,11,15,19,23,27,31,35,39,43,47,51,55,59,63}
x=emb[0].copy(); gidx=0; fidx=0
for layer in range(64):
    if layer in attn_layers:
        x=attn[layer].reshape(16,5120)[0]
        fidx+=1
    else:
        x=x+gdn_forward_cpu(x,layer)
        x=mlp[layer].reshape(16,5120)[0]
        gidx+=1
    if layer in (60,61,62):
        print(f'  at layer{layer} |x|={np.linalg.norm(x):.1f}')
# final_norm (GGUF-1.0)
fn_off,_,_=obj_of('text/final_norm')
fnw=read_bf16_obj(fn_off,5120)
inv=1.0/np.sqrt(np.mean(x.astype(np.float64)**2)+1e-6)
xf=(x*inv*(fnw+1.0)).astype(np.float32)
eng_fh=np.frombuffer(open('fix2_final_hidden.bin','rb').read(),dtype='<u2').astype('<u4')
eng_fh=(eng_fh<<np.uint32(16)).view('<f4')
c=cos(xf, eng_fh)
print(f'final_norm vs engine final_hidden: cos={c:.6f} |cpu|={np.linalg.norm(xf):.2f} |eng|={np.linalg.norm(eng_fh):.2f}')
# lm_head sampled logits compare: full vocab too slow; sample token = argmax
# use output_head q4_k
lg_cpu=lmhead(x, [9419])
print('cpu logit for token 9419:',lg_cpu[0])
