# decode step1->step2 GDN state 链验证（同 run 14:36 受控数据）
# 输入:
#   gdn_state_in_0_s1.bin = step1 source state [48,128,128]
#   gdn_q/k/v_0_s1.bin    = step1 conv 输出 (q[2048] k[2048] v[6144])
#   gdn_g_0_s1.bin / gdn_beta_0_s1.bin = [48]
# 复算: state_new = alpha*state + outer(beta*(v - alpha*state@kn), kn); 对比 gdn_state_in_0_s2.bin
# qwen3.5 GDN: 16 q-heads(128), 48 v-heads(128); value_head vh -> q_head = vh//3
# 注意 q/k 经 RMSNorm (qn/kn) 后进入 scan —— 需确认 engine 是否带 norm
import numpy as np
exec(open('gdn_chain_isolate.py').read().split('# 1) input_norm')[0])
def cos(a,b):
    a=np.asarray(a,np.float64).ravel(); b=np.asarray(b,np.float64).ravel()
    return float(np.dot(a,b)/max(np.linalg.norm(a)*np.linalg.norm(b),1e-30))

layer=0
Dv=128; Dk=128; Hq=16; Hv=48

st1 = np.fromfile('gdn_state_in_0_s1.bin', dtype='<f4').reshape(Hv, Dk, Dv).astype(np.float64)
st2 = np.fromfile('gdn_state_in_0_s2.bin', dtype='<f4').reshape(Hv, Dk, Dv).astype(np.float64)
qq = bf('gdn_q_0_s1.bin').reshape(Hq, Dk).astype(np.float64)   # conv 输出 q [16,128]
kk = bf('gdn_k_0_s1.bin').reshape(Hq, Dk).astype(np.float64)
vv = bf('gdn_v_0_s1.bin').reshape(Hv, Dv).astype(np.float64)
g = np.fromfile('gdn_g_0_s1.bin', dtype='<f4').astype(np.float64)
bta = np.fromfile('gdn_beta_0_s1.bin', dtype='<f4').astype(np.float64)
scale = np.exp(g)  # alpha = exp(g)

# RMSNorm on q/k? 先无 norm 直接算, 观察是否匹配
st_new = np.zeros_like(st1)
for vh in range(Hv):
    qh = vh // 3
    kn = kk[qh]                       # [Dk]
    alpha = float(scale[vh]); beta = float(bta[vh])
    S = st1[vh]                       # [Dk,Dv]
    partial = S @ kn                  # [Dv]   state[dk,dv] @ kn[dk] -> [dv]
    delta = beta * (vv[vh] - alpha * partial)
    st_new[vh] = alpha * S + np.outer(delta, kn)
print('state 链 s1->s2 (无 q/k norm):')
for vh in [0,1,2,3,16,47]:
    print('  vh=%d cos=%.6f' % (vh, cos(st_new[vh], st2[vh])))
print('  overall cos=%.6f' % cos(st_new, st2))

# 再试 q/k 带 RMSNorm (层内 norm: 对每个 head 的 128 维做 rmsnorm)
def rmsnorm_head(h):
    h = np.asarray(h, np.float64)
    return h / np.sqrt(np.mean(h**2) + 1e-6)
qn = np.array([rmsnorm_head(qq[i]) for i in range(Hq)])
kn2 = np.array([rmsnorm_head(kk[i]) for i in range(Hq)])
st_new2 = np.zeros_like(st1)
for vh in range(Hv):
    qh = vh // 3
    S = st1[vh]; alpha = float(scale[vh]); beta = float(bta[vh])
    partial = S @ kn2[qh]
    delta = beta * (vv[vh] - alpha * partial)
    st_new2[vh] = alpha * S + np.outer(delta, kn2[qh])
print('state 链 s1->s2 (带 q/k rmsnorm):')
print('  overall cos=%.6f' % cos(st_new2, st2))