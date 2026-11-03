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
mlp=recs('mlp'); gdnin=recs('gdn-in'); attnin=recs('attn-in'); attn=recs('attn')
emb=recs('embed')[-1].reshape(16,5120)
attn_layers={3,7,11,15,19,23,27,31,35,39,43,47,51,55,59,63}
x=emb[0].copy(); gidx=0; fidx=0
for layer in range(64):
    if layer in attn_layers:
        x=attn[layer].reshape(16,5120)[0]
        fidx+=1
    else:
        gi=gdnin[gidx].reshape(16,5120)
        c=cos(x,gi[0])
        if c<0.999: print(f'  layer{layer:2d} (gdn) in cos={c:.6f} <<<')
        x=x+gdn_forward_cpu(x,layer)
        x=mlp[layer].reshape(16,5120)[0]  # use engine FFN output
        gidx+=1
print('done. GDN layers all checked (unless marked <<<)')
