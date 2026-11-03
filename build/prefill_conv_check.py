# 决定性：prefill conv 复算（同 run 数据，无外部输入依赖）
# 输入: gdn_qkv.bin (prefill 投影 [133,10240] token-major), W (artifact conv 权重)
# 复算: out[t] = silu(w0*state0 + w1*state1 + w2*state2 + w3*qkv[t]), state 初始 0 滚动
# 对比: gdn_q.bin / gdn_k.bin / gdn_v.bin (prefill conv 输出, token-major)
# 如果 prefill conv 输出对 -> conv 数学对; 如果不对 -> prefill conv 就错了(root cause!)
import numpy as np
exec(open('gdn_chain_isolate.py').read().split('# 1) input_norm')[0])
def silu(x): return x/(1+np.exp(-x))

qkv = bf('gdn_qkv.bin').reshape(133, 10240).astype(np.float32)  # token-major
conv_off, conv_sh, _ = obj_of(f'text/layers/0/gdn/convolution')
cu=np.frombuffer(data[HDR+conv_off:HDR+conv_off+4*10240*2],dtype='<u2').astype('<u4')
W=(cu << np.uint32(16)).view('<f4').reshape(4,10240)  # [tap][channel]

T = qkv.shape[0]
# 滚动 conv
state = np.zeros((3, 10240), np.float32)
out = np.zeros((T, 10240), np.float32)
for t in range(T):
    acc = W[0]*state[0] + W[1]*state[1] + W[2]*state[2] + W[3]*qkv[t]
    out[t] = silu(acc)
    state = np.roll(state, 1, axis=0)
    state[0] = qkv[t]  # 最新的进 state[0]? 需与 kernel 一致: prefill 滚动 s0=s1,s1=s2,s2=p
# 用 kernel 一致的滚动: conv_state_out[s]=x[T-3+s], decode 读 s0=state[c]=x[T-3]
# 稳妥: 直接按 causal 窗口算 out[t] = silu(w0*x[t-3]+w1*x[t-2]+w2*x[t-1]+w3*x[t]), x<0 视为 0
def cos(a,b):
    a=np.asarray(a,np.float64).ravel(); b=np.asarray(b,np.float64).ravel()
    return float(np.dot(a,b)/max(np.linalg.norm(a)*np.linalg.norm(b),1e-30))
out2 = np.zeros_like(out)
for t in range(T):
    acc = np.zeros(10240, np.float32)
    for d in range(4):
        xt = qkv[t-(3-d)] if t-(3-d) >= 0 else 0.0
        acc += W[d]*xt
    out2[t] = silu(acc)

qe = bf('gdn_q.bin').reshape(T, 2048)
ke = bf('gdn_k.bin').reshape(T, 2048)
ve = bf('gdn_v.bin').reshape(T, 6144)
eng = np.concatenate([qe, ke, ve], axis=1)  # [T, 10240]

print('=== prefill conv 复算 vs engine (同 run) ===')
print('overall cos=', round(cos(out2, eng),5))
print('  q cos=', round(cos(out2[:,:2048], qe),5))
print('  k cos=', round(cos(out2[:,2048:4096], ke),5))
print('  v cos=', round(cos(out2[:,4096:], ve),5))
print('norms: cpu=%.2f eng=%.2f' % (np.linalg.norm(out2), np.linalg.norm(eng)))
# 逐 token 看最后一个 token
for seg,nm,ro in [(0,2048,'q'),(2048,2048,'k'),(4096,6144,'v')]:
    print('  last-token %s cos=%.5f' % (nm, cos(out2[132,seg:seg+ro], eng[132,seg:seg+ro])))