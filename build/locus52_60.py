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
mlp=recs('mlp'); attnin=recs('attn-in'); attn=recs('attn'); gdnin=recs('gdn-in'); gdn=recs('gdn')
emb=recs('embed')[-1].reshape(16,5120)
attn_layers={3,7,11,15,19,23,27,31,35,39,43,47,51,55,59,63}
# rebuild x using engine dumps until layer 51 (attn), then CPU gdn for 52+
x=emb[0].copy(); gidx=0; fidx=0
for layer in range(52):
    if layer in attn_layers:
        x=attn[layer].reshape(16,5120)[0]; fidx+=1
    else:
        x=x+gdn_forward_cpu(x,layer)
        x=mlp[layer].reshape(16,5120)[0]; gidx+=1
print(f'after layer51: |x|={np.linalg.norm(x):.1f}')
# now layer52-62 GDN with engine dump cross-check each step
for layer in range(52,63):
    gi=gdnin[gidx].reshape(16,5120)
    c_in=cos(x,gi[0])
    # cpu gdn
    x_cpu=x+gdn_forward_cpu(x,layer)
    g_eng=gdn[layer].reshape(16,5120)[0]
    c_g=cos(x_cpu,g_eng)
    print(f'layer{layer:2d} gdn: in cos={c_in:.5f}  after-gdn cos={c_g:.5f} |x_in|={np.linalg.norm(x):.1f} |x_out_cpu|={np.linalg.norm(x_cpu):.1f} |eng_out|={np.linalg.norm(g_eng):.1f}')
    # continue with engine mlp output to keep x aligned with engine path
    x=mlp[layer].reshape(16,5120)[0]
    gidx+=1
