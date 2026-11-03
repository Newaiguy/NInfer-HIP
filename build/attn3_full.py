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
attnin=recs('attn-in'); attn=recs('attn')
ai=attnin[0].reshape(16,5120)   # layer3 input
aeng=attn[3].reshape(16,5120)   # layer3 mixer output (x_add)
in_off,_,_=obj_of('text/layers/3/input_norm')
inw=read_bf16_obj(in_off,5120)
q_off,_,qfmt=obj_of('text/layers/3/attention/query')
g_off,_,gfmt=obj_of('text/layers/3/attention/gate')
k_off,_,kfmt=obj_of('text/layers/3/attention/key')
v_off,_,vfmt=obj_of('text/layers/3/attention/value')
o_off,_,ofmt=obj_of('text/layers/3/attention/output')
eps=1e-6
D,H,KV,T=256,24,4,16
t=0
x=ai[t].astype(np.float64)
inv=1.0/np.sqrt(np.mean(x**2)+eps)
h=(x*inv*(inw+1.0)).astype(np.float32)
q=matmul_quant(q_off,6144,5120,qfmt,h)
g=matmul_quant(g_off,6144,5120,gfmt,h)
k=matmul_quant(k_off,1024,5120,kfmt,h)
v=matmul_quant(v_off,1024,5120,vfmt,h)
# attention for token t=0 (single key): out = v per GQA group
a=np.zeros(6144,np.float32)
# q/k norm: attention uses q_norm/k_norm weights
qn_off,_,_=obj_of('text/layers/3/attention/query_norm')
kn_off,_,_=obj_of('text/layers/3/attention/key_norm')
qnw=read_bf16_obj(qn_off,256); knw=read_bf16_obj(kn_off,256)
qm=q.reshape(24,256); km=k.reshape(4,256); vm=v.reshape(4,256)
for hh in range(24):
    kv=hh//6
    qn=qm[hh]/np.sqrt(np.mean(qm[hh]**2)+eps)*(qnw+1.0)
    kn=km[kv]/np.sqrt(np.mean(km[kv]**2)+eps)*(knw+1.0)
    s=float(np.dot(qn,kn)*(1/16))
    p=float(np.exp(s))
    a[hh*256:(hh+1)*256]=vm[kv]*p
# gate
sg=1.0/(1.0+np.exp(-g)).reshape(24,256)
a_g=a.reshape(24,256)*sg
# o_proj
o=matmul_quant(o_off,5120,6144,ofmt,a_g.reshape(6144))
xadd=x.astype(np.float32)+o
c=cos(xadd,aeng[t])
print(f'layer3 full attn tok{t}: cos={c:.6f} |cpu|={np.linalg.norm(xadd):.2f} |eng|={np.linalg.norm(aeng[t]):.2f}')
