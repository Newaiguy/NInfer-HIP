# CPU reference: layer0 GDN causal_conv1d, compare engine qc/kc/vc dump (gdn_qkcv.bin).
# Engine dumps qc (2048x7) kc (2048x7) vc (6144x7) as bf16; CPU redoes silu(conv(qkv)).
import struct, numpy as np

def bf16_to_f32(u):
    # u : uint16 array -> float32 (bits<<16)
    v = u.astype('<u4') << np.uint32(16)
    return v.view('<f4')

# --- engine dump: qc|kc|vc concatenated bf16 ---
raw = open(r'D:\ninfer-hip-migrate\build\gdn_qkcv.bin','rb').read()
n = len(raw)//2
u = np.frombuffer(raw, dtype='<u2').astype('<u4')
allv = bf16_to_f32(u)
T = 7
qc = allv[:2048*T].reshape(T,2048)
kc = allv[2048*T:4096*T].reshape(T,2048)
vc = allv[4096*T:10240*T].reshape(T,6144)
print('engine qc absmax=%.5f kc absmax=%.5f vc absmax=%.5f' % (
    np.abs(qc).max(), np.abs(kc).max(), np.abs(vc).max()))

# --- CPU reference from qkv dump ---
qkv_u = np.frombuffer(open(r'D:\ninfer-hip-migrate\build\gdn_qkv.bin','rb').read(), dtype='<u2').astype('<u4')
qkv = bf16_to_f32(qkv_u).reshape(T,10240)
W_u = np.frombuffer(open(r'D:\ninfer-hip-migrate\build\conv_w.bin','rb').read(), dtype='<u2').astype('<u4')
W = bf16_to_f32(W_u).reshape(4,10240)  # [r][c]
state_u = np.frombuffer(open(r'D:\ninfer-hip-migrate\build\conv_state_in.bin','rb').read(), dtype='<u2').astype('<u4')
state = bf16_to_f32(state_u).reshape(3,10240)  # [s][c], s=0..2 = positions t-3..t-1 (before T=7)

def silu(x): return x/(1+np.exp(-x))

# engine conv kernel: out[t][c] = silu(W[0][c]*x_{t-3} + W[1][c]*x_{t-2} + W[2][c]*x_{t-1} + W[3][c]*x_t)
# x_{t} for t<0 -> state: x_{-1}=state[2], x_{-2}=state[1], x_{-3}=state[0]
out = np.zeros((T,10240), np.float32)
for t in range(T):
    acc = np.zeros(10240, np.float32)
    for r in range(4):
        pos = t - (3 - r)  # r=0 -> t-3, r=1 -> t-2, r=2 -> t-1, r=3 -> t
        if pos < 0:
            src = state[3 + pos]  # pos=-3->state0, -2->state1, -1->state2
        else:
            src = qkv[pos]
        acc += W[r] * src
    out[t] = silu(acc)

ref_qc = out[: ,:2048]
ref_kc = out[: ,2048:4096]
ref_vc = out[: ,4096:]
def cos(a,b):
    a=a.ravel().astype(np.float64); b=b.ravel().astype(np.float64)
    return float(np.dot(a,b)/max(np.sqrt(np.dot(a,a))*np.sqrt(np.dot(b,b)),1e-30))
print('cos qc=%.6f kc=%.6f vc=%.6f' % (cos(ref_qc,qc), cos(ref_kc,kc), cos(ref_vc,vc)))
print('t0 qc eng[0:6]=%s' % np.round(qc[0,:6],4))
print('t0 qc ref[0:6]=%s' % np.round(ref_qc[0,:6],4))
print('absdiff qc max=%.5f kc max=%.5f vc max=%.5f' % (
    np.abs(qc-ref_qc).max(), np.abs(kc-ref_kc).max(), np.abs(vc-ref_vc).max()))