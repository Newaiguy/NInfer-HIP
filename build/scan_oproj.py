# 扫描全部 48 GDN 层的 o_proj (用 engine 的 on + CPU 官方反量化 -> delta vs engine delta)
# 定位哪些权重格式的 engine 实现有 bug
import numpy as np, struct, json
exec(open('gdn_chain_isolate.py').read().split('# 1) input_norm')[0])
def cos(a,b):
    a=np.asarray(a,np.float64).ravel(); b=np.asarray(b,np.float64).ravel()
    return float(np.dot(a,b)/max(np.linalg.norm(a)*np.linalg.norm(b),1e-30))
D=open('layer_all10.bin','rb').read()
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
real_attn={3,7,11,15,19,23,27,31,35,39,43,47,51,55,59,63}
gidx=0
results=[]
for layer in range(64):
    if layer in real_attn: continue
    xin=get_all('gdn-in',layer)[1][0].astype(np.float32)
    e_gdn=get_all('gdn',layer)[1][0].astype(np.float32)
    eng_delta=(e_gdn-xin).astype(np.float32)
    on=bf(f'gdn_on_{gidx}_s1.bin').astype(np.float32)
    out_off,out_sh,out_fmt=obj_of(f'text/layers/{layer}/gdn/output')
    delta=matmul_quant(out_off,out_sh[0],6144,out_fmt,on)
    c=cos(delta,eng_delta)
    results.append((layer,gidx,out_fmt,c,np.linalg.norm(delta),np.linalg.norm(eng_delta)))
    gidx+=1
print(f'{"layer":>4} {"gidx":>4} {"fmt":>12} {"cos":>10} {"|d|cpu":>8} {"|d|eng":>8}')
for layer,gidx,fmt,c,dc,de in results:
    flag='' if c>0.99 else '  *** BAD'
    print(f'{layer:>4} {gidx:>4} {fmt:>12} {c:>10.6f} {dc:>8.3f} {de:>8.3f}{flag}')
from collections import Counter
bad=[(l,g,f,c) for l,g,f,c,_,_ in results if c<0.9]
print('\nBAD layers (cos<0.9):', len(bad))
for b in bad: print('  ', b)
print('\n格式分布 of BAD:', Counter(f for _,_,f,_ in bad))