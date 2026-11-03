# per-head cos: CPU conv 复算 vs engine gdn q/k/v dumps
import numpy as np, struct
exec(open('gdn_chain_isolate.py').read().split('# 1) input_norm')[0])

layer=0; s=1; k=5120
x1 = get_all('gdn-in', layer)[s][0].astype(np.float32)
in_off, in_sh, _ = obj_of(f'text/layers/{layer}/input_norm')
inw = read_bf16_obj(in_off, k)
inv = 1.0/np.sqrt(np.mean(x1.astype(np.float64)**2) + 1e-6)
h = (x1.astype(np.float32) * float(inv) * (inw + 1.0)).astype(np.float32)
def proj(bk, rows):
    off, sh, fmt = obj_of(bk)
    return matmul_quant(off, rows, k, fmt, h)
q=proj(f'text/layers/{layer}/gdn/query',2048); kk=proj(f'text/layers/{layer}/gdn/key',2048); v=proj(f'text/layers/{layer}/gdn/value',6144)
qkv=np.concatenate([q,kk,v])
conv_off, conv_sh, _ = obj_of(f'text/layers/{layer}/gdn/convolution')
cu=np.frombuffer(data[HDR+conv_off:HDR+conv_off+4*10240*2],dtype='<u2').astype('<u4')
W=(cu << np.uint32(16)).view('<f4').reshape(4,10240)
cs=bf('conv_state_in_0_s1.bin').reshape(10240,3)
conv_pre = W[0]*cs[:,0]+W[1]*cs[:,1]+W[2]*cs[:,2]+W[3]*qkv
conv_out = (conv_pre/(1+np.exp(-conv_pre))).astype(np.float32)
qe=bf('gdn_q_0_s1.bin'); ke=bf('gdn_k_0_s1.bin'); ve=bf('gdn_v_0_s1.bin')
eng=np.concatenate([qe,ke,ve])
print('overall cos=%.5f' % cos(conv_out, eng))
for seg, rows, nheads, nm in [(0,2048,16,'q'),(2048,2048,16,'k'),(4096,6144,48,'v')]:
    hd = rows//nheads
    print('--- %s ---' % nm)
    rowstrs=[]
    for i in range(nheads):
        a = conv_out[seg+i*hd:seg+(i+1)*hd]; b = eng[seg+i*hd:seg+(i+1)*hd]
        rowstrs.append('%s[%2d] cos=%.4f' % (nm,i,cos(a,b)))
    for i in range(0,len(rowstrs),4):
        print('  '.join(rowstrs[i:i+4]))
