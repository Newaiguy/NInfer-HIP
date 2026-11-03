# CPU reference for GDN recurrent t=0 output (o), from engine dumps.
# Layout (DirectAccess, row-major [token][head][dim]):
#   q/k: [T][H_qk][D], D=128, H_qk=16, qk width 2048
#   v:   [T][H_v][D],  H_v=48, v width 6144
#   g/beta: [T][H_v]  (load_source_gate offset = token*H_v + value_head)
#   out:  [T][H_v][D]
# Math per token (state init 0):
#   alpha = expf(g)
#   key_norm = L2-normalize(key) (sum over D=128 per head, eps 1e-6)
#   for each value row r: partial = state[r] dot key_norm (full 128 sum)
#                        delta   = beta * (v_r - alpha*partial)
#                        state[r] = alpha*state[r] + delta*key_norm
#   q_norm = L2-normalize(q)
#   out[r] = (state[r] dot q_norm) * scale, scale = 1/sqrt(128)
# Only token 0 verified here (state starts at 0; out[0] uses post-update state).
import struct, numpy as np

def bf(u): return (u.astype('<u4') << np.uint32(16)).view('<f4')
def load_bf(name):
    raw = open(name,'rb').read()
    return bf(np.frombuffer(raw,dtype='<u2'))

T, D, Hq, Hv = 7, 128, 16, 48
allv = load_bf(r'D:\ninfer-hip-migrate\build\gdn_qkcv.bin')  # 71680 = 10240*7
qc = allv[:2048*T]
kc = allv[2048*T:4096*T]
vc = allv[4096*T:10240*T]
q = qc.reshape(T, 2048)[:, :Hq*D].reshape(T, Hq, D)   # [t][h][d]
k = kc.reshape(T, 2048)[:, :Hq*D].reshape(T, Hq, D)
v = vc.reshape(T, 6144)[:, :Hv*D].reshape(T, Hv, D)

g = np.frombuffer(open(r'D:\ninfer-hip-migrate\build\gdn_g.bin','rb').read(), dtype='<f4')
beta = np.frombuffer(open(r'D:\ninfer-hip-migrate\build\gdn_beta.bin','rb').read(), dtype='<f4')
g = g.reshape(T, Hv)
beta = beta.reshape(T, Hv)

o_eng = load_bf(r'D:\ninfer-hip-migrate\build\gdn_o.bin')  # 6144 = t0 [h][d]
o_eng = o_eng.reshape(Hv, D)

scale = 1.0/np.sqrt(D)
EPS = 1e-6

def l2norm(x):
    n = np.sqrt((x*x).sum(axis=-1, keepdims=True) + EPS)
    return x/n

# replicate engine: key at token 0 is loaded & normalized before loop; per token update.
state = np.zeros((Hv, D, D), np.float64)  # value_head x D(v-rows) x D(qk-cols)
# group: Hv/Hq = 3 value heads share one qk head
qk_of_vh = np.arange(Hv)//(Hv//Hq)
out = np.zeros((Hv, D), np.float32)

k0n = l2norm(k[0])  # [Hq][D]
q0n = l2norm(q[0])  # [Hq][D]
for vh in range(Hv):
    qh = qk_of_vh[vh]
    alpha = float(np.exp(g[0, vh]))
    bta = float(beta[0, vh])
    v0 = v[0, vh].astype(np.float64)
    # update state row r over D: state[r] starts 0 -> state[r] = beta*v0 * k0n (all dims)
    # engine: state tile is dv=4 rows x 128 cols per warp; rows are v dims r in [dv_block]
    for r in range(D):
        partial = float(np.dot(state[vh, r, :], k0n[qh]))
        delta = bta*(v0[r] - alpha*partial)
        state[vh, r, :] = alpha*state[vh, r, :] + delta*k0n[qh]
    out[vh] = (state[vh, :, :] @ q0n[qh]).astype(np.float32) * scale

# engine stores bf16 -> compare
def cos(a,b):
    a=a.ravel().astype(np.float64); b=b.ravel().astype(np.float64)
    return float(np.dot(a,b)/max(np.sqrt(np.dot(a,a))*np.sqrt(np.dot(b,b)),1e-30))
print('o eng absmax=%.5f' % np.abs(o_eng).max())
print('o cpu absmax=%.5f' % np.abs(out).max())
print('cos o=%.6f' % cos(o_eng, out))
print('o eng[0:8]=%s' % np.round(o_eng[0,:8],5))
print('o cpu[0:8]=%s' % np.round(out[0,:8],5))
d = np.abs(o_eng.astype(np.float64)-out)
print('absdiff max=%.5f  per-head max first6=%s' % (d.max(), np.round(d.max(axis=1)[:6],5)))
# also check NaN
print('eng nan=%d cpu nan=%d' % (np.isnan(o_eng).sum(), np.isnan(out).sum()))