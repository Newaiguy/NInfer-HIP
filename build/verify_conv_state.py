# 验证 conv_state：CPU prefill qkv 历史 vs 引擎 decode step1 读取的 conv_state
# conv: y[t] = Wc[0]*qkv[t-3] + Wc[1]*qkv[t-2] + Wc[2]*qkv[t-1] + Wc[3]*qkv[t]
# conv_state 保存最后 3 个 qkv（w0=2步前, w1=1步前, w2=上一步）——[w][c] 布局 3x10240
import numpy as np, struct, os
os.chdir('D:/ninfer-hip-migrate/build')
exec(open('layer_bisect.py').read().split('if __name__')[0])
silu = lambda x: x/(1+np.exp(-x))
def cos(a,b):
    a=np.asarray(a,np.float64).ravel(); b=np.asarray(b,np.float64).ravel()
    return float(np.dot(a,b)/max(np.linalg.norm(a)*np.linalg.norm(b),1e-30))
def get0(tag, l):
    d, t, p = RECS[(tag, l)]
    u = np.frombuffer(D[p:p+d*t*2], dtype='<u2').astype('<u4')
    return (u << np.uint32(16)).view('<f4').reshape(d, t).T
layer=37; gidx=28
x = get0('gdn-in', gidx).astype(np.float32)
in_off,_,_ = obj_of(f'text/layers/{layer}/input_norm'); inw = read_bf16_obj(in_off, 5120)
inv = (1.0/np.sqrt(np.mean(x.astype(np.float64)**2,axis=1,keepdims=True)+1e-6)).astype(np.float32)
h = (x.astype(np.float32)*inv*(inw+1.0)).astype(np.float32)
def dw(bk, rows):
    off,sh,fmt = obj_of(bk)
    bpb=BB[fmt]; deqfn=DEQF[fmt]; nblk=sh[1]//256; rb=nblk*bpb
    M=np.zeros((rows,sh[1]),np.float32)
    for r in range(rows):
        base=HDR+off+r*rb
        M[r]=np.concatenate([deqfn(data[base+bb*bpb:base+(bb+1)*bpb]) for bb in range(nblk)])
    return M
q = h @ dw(f'text/layers/{layer}/gdn/query',2048).T
k = h @ dw(f'text/layers/{layer}/gdn/key',2048).T
v = h @ dw(f'text/layers/{layer}/gdn/value',6144).T
qkv = np.concatenate([q,k,v],axis=1)  # [16,10240]
# CPU conv_state after 16 tokens: 最后3个 qkv = qkv[13], qkv[14], qkv[15]
# 引擎布局 conv_state_in_28_s1.bin: 本行动确认 (bf16 3x10240 = 61440 bytes)
st = np.fromfile('conv_state_in_28_s1.bin', dtype='<u2').astype('<u4')
st = (st<<np.uint32(16)).view('<f4')
print('conv_state raw len:', len(st), 'expected 3*10240=30720')
# 布局试 [w][c]: w0=qkv[13], w1=qkv[14], w2=qkv[15]
for layout_name, idx in [('w0=13,w1=14,w2=15', [13,14,15]), ('w0=11,w1=12,w2=13',[11,12,13]), ('zero?', None)]:
    if idx is None:
        cosv = cos(np.zeros_like(qkv[0]), st[2*10240:3*10240])
        print('  zero vs w2:', cosv)
        continue
    w0 = qkv[idx[0]]; w1 = qkv[idx[1]]; w2 = qkv[idx[2]]
    c0 = cos(w0, st[0*10240:1*10240])
    c1 = cos(w1, st[1*10240:2*10240])
    c2 = cos(w2, st[2*10240:3*10240])
    print(f'layout {layout_name}: w0={c0:.6f} w1={c1:.6f} w2={c2:.6f}')
# 也许布局是 [c][w] (交错)? 即 st 按 3 个 channel-major 块
st3 = st.reshape(3, 10240)
c0 = cos(qkv[15], st3[0]); c1 = cos(qkv[14], st3[1]); c2 = cos(qkv[13], st3[2])
print(f'[c][w] 3x10240: row0 vs qkv15={c0:.6f} row1 vs qkv14={c1:.6f} row2 vs qkv13={c2:.6f}')