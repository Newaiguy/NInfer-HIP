# 决定性: 用 layer_all11 的引擎各层输出串成 prefill final hidden
# -> CPU final_norm + lm_head -> 对比引擎预填 logits(采样 top)
# 完全避开 iq1_m CPU 复刻: 用引擎每层 mlp 输出作层间传递
import numpy as np, struct, json

exec(open('layer_bisect.py').read().split('if __name__')[0])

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

# 层间传递: embed -> gdn-in0 -> gdn0 -> mlp0 -> gdn-in1 ...
# 用 engine 各层输出串接, 验证链一致性 + 最后 logits
real_attn={3,7,11,15,19,23,27,31,35,39,43,47,51,55,59,63}
# chain: after each layer, next layer input should == mlp output
# 但 gdn-in tag 用 gidx, attn-in 用 fidx! 所以不能用 tag 串接崩溃
# 直接验证最终 x: 每层 engine mlp 输出 (real layer tag)
# prefill 结束 x = mlp[63] 输出 (64 层后)
# 但注意顺序: layer l 的 mlp dump 是该层 post-mixer+ffn 后
for l in range(64):
    mlp_data=get_all('mlp',l)
    if len(mlp_data)==0: 
        print(f'layer {l}: NO mlp dump'); break
# 链: mlp[l] 输出应等于 gdn-in[l+1](gidx) 或 mlp[l] 直接作为下个 mixer 输入
# 直接用各层 mlp 输出模拟前向: x_l+1 = mlp_l(x)
# 验证: mlp[l] dump == gdn-in 下一个? 不完全等价, 但可以验证
# 关键: final hidden = mlp[63] 输出? 还是要经过每层 mixer+ffn?
# 实际上 dump 的 mlp[l] 就是该层完整输出 (mixer+ffn 后), 所以 final = mlp[63]

# 验证链: mlp[l] 与下一层输入 (gdn-in with gidx if GDN layer, or attn-in with fidx)
gidx=0; fidx=0
prev= get_all('embed',-1)[0][0].astype(np.float32)
ok=True
for l in range(64):
    if l in real_attn:
        ai=get_all('attn-in',fidx)[0][0].astype(np.float32)
        c=cos(prev,ai)
        if c<0.999: print(f'chain break @ attn {l}: {c:.6f}'); ok=False
        mlp=get_all('mlp',l)[0][0].astype(np.float32)
        prev=mlp
        fidx+=1
    else:
        gi=get_all('gdn-in',gidx)[0][0].astype(np.float32)
        c=cos(prev,gi)
        if c<0.999: print(f'chain break @ gdn {l}: {c:.6f}'); ok=False
        mlp=get_all('mlp',l)[0][0].astype(np.float32)
        prev=mlp
        gidx+=1
print('chain complete to layer 63, final x norm:', np.linalg.norm(prev), 'ok=', ok)

# final_norm
fn_off,_,_=obj_of('text/final_norm')
fnw=read_bf16_obj(fn_off,5120)
inv=1.0/np.sqrt(np.mean(prev.astype(np.float64)**2)+1e-6)
xf=(prev.astype(np.float32)*float(inv)*(fnw+1.0)).astype(np.float32)
print('final_norm x norm:', np.linalg.norm(xf))

# lm_head: output_head [248320, 5120] - 全 vocab 太慢. 采样关键 token 对比
# 采样 top: 248046, 248045, 760, 71093, 2, 58, 248044, 248069, 1076, 17
toks=[248046,248045,760,71093,2,58,248044,248069,1076,17,9419,9906]
lg={}
for t in toks:
    lg[t]=lmhead(prev,[t])[0]  # lmhead 用 prev 还是 xf? 看 chain_final 用 x
# 排序打印
for t in sorted(lg,key=lg.get,reverse=True):
    print(f'  token {t}: logit={lg[t]:.3f}')
print('engine sampled: 248046 top. CPU top:', max(lg,key=lg.get))