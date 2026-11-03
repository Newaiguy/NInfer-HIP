# 修正解析后的全链逐层验证: layers_xp.bin 同 run 数据
# 每个 GDN 层: gdn-in[i] (输入) -> [gdn_mix] -> gdn[i] (mixer 输出) -> [mlp] -> mlp[i] = gdn-in[i+1]
import numpy as np, struct, os, shutil
os.chdir('D:/ninfer-hip-migrate/build')
shutil.copyfile('layers_xp.bin','layers_fix.bin')
exec(open('layer_bisect.py').read().split('if __name__')[0])
def bf16_raw(data, shp):
    u=np.frombuffer(data,dtype='<u2').astype('<u4')
    return (u<<np.uint32(16)).view('<f4').reshape(*shp)
def cos(a,b):
    a=np.asarray(a,np.float64).ravel(); b=np.asarray(b,np.float64).ravel()
    return float(np.dot(a,b)/max(np.linalg.norm(a)*np.linalg.norm(b),1e-30))
D=open('layers_xp.bin','rb').read()
recs={}; pos=0
while pos+72<=len(D):
    h2=struct.unpack('<18i',D[pos:pos+72]); d,ll,tt=h2[15],h2[16],h2[17]
    tag=D[pos:pos+15].split(b'\0')[0].decode('ascii','replace')
    recs.setdefault((tag,ll),[]).append((d,tt,pos+72)); pos+=72+d*tt*2
def get(tag,ll,idx=0):
    d,tt,p=recs[(tag,ll)][idx]
    return bf16_raw(D[p:p+d*tt*2], (tt,d))  # 正确 [T,D]
# gdn 记录: layer 号 = 真实层 (0-63); gdn-in/mlp: gidx (0-47 GDN 层 + 真实层全有?)
# 从 c2.log 我们知道 gdn-in 有 96 条 (48 prefill + 48 decode), gdn 也有 96
# layers_xp 是 max-new=1: prefill 112 + decode 1
print('记录结构:')
for tag in ['embed','gdn-in','gdn','mlp','attn-in','h-norm','q-proj','attn-out','x-add','attn','final-pre','embed-d']:
    if tag in recs:
        ls=[ll for ll,d,tt in recs[tag]]
        print('  %-9s %d 条, layer: %s' % (tag, len(recs[tag]), sorted(set(ls))[:12]))
# 层间一致性: 对 GDN 层 (真实层 0,1,2 是 GDN; gdn 记录 layer=真实层号)
# gdn-in[gidx] 是 GDN 层输入, gdn[layer] 是 GDN 输出(mixer后), mlp[layer] 是 FFN 后
# 验证: gdn-in[0] = embed
emb=get('embed',-1,0)
gin0=get('gdn-in',0,0)
print('\nembed vs gdn-in[0]: cos=%.10f' % cos(emb,gin0))
# gdn[layer=0] 是 GDN mixer 输出 (真实 layer 0 是 GDN)
g0=get('gdn',0,0)
print('gdn[layer0] norm=%.4f' % np.linalg.norm(g0))
# mlp[layer=0] 是 FFN 后
m0=get('mlp',0,0)
# gdn-in[1] 是下一个 GDN 层输入 = mlp[0]? (若 layer 1 是 GDN)
print('mlp[layer0] vs gdn-in[1]: cos=%.10f' % cos(m0, get('gdn-in',1,0)))
# 逐 GDN 层检查: mlp[真实层] vs gdn-in[gidx+1]
# 需要真实层号与 gidx 的映射: gdn 记录用真实 layer, gdn-in 用 gidx
# 打印 gdn 记录的 layer 值
print('\ngdn 记录的 layer 值:', sorted(set(ll for ll,d,tt in recs['gdn'])))
