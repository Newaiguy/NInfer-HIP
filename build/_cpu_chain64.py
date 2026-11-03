import numpy as np, struct
exec(open('layer_bisect.py').read().split('if __name__')[0])
def get_all(tag, l):
    D=open('layer_all5.bin','rb').read(); pos=0
    while pos+72<=len(D):
        h2=struct.unpack('<18i',D[pos:pos+72]); d,ll,tt=h2[15],h2[16],h2[17]
        t=D[pos:pos+15].split(b'\0')[0].decode('ascii','replace')
        if t==tag and ll==l:
            u=np.frombuffer(D[pos+72:pos+72+d*tt*2],dtype='<u2').astype('<u4')
            return (u<<np.uint32(16)).view('<f4').reshape(tt,d).squeeze(0)
        pos+=72+d*tt*2
    raise KeyError((tag,l))
D=open('layer_all5.bin','rb').read()
ATTN={3,7,11,15,19,23,27,31,35,39,43,47,51,55,59,63}
x=get_all('gdn-in',0).astype(np.float32); gidx=0
for layer in range(64):
    if layer in ATTN:
        x=get_all('attn',layer).astype(np.float32)
        x=ffn_cpu(x,layer)
    else:
        x=gdn_forward_cpu(x,layer)
        x=ffn_cpu(x,layer)
        gidx+=1
    if layer % 8 == 0: print(f'layer {layer} |x|={np.linalg.norm(x):.1f}', flush=True)
fin_off,_,_=obj_of('text/final_norm'); fnw=read_bf16_obj(fin_off,5120)
inv=1.0/np.sqrt(np.mean(x.astype(np.float64)**2)+1e-6)
xf=(x*inv*(fnw+1.0)).astype(np.float32)
np.save('cpu_chain64_final.npy', xf)
print('saved cpu_chain64_final.npy |xf|', np.linalg.norm(xf), flush=True)
