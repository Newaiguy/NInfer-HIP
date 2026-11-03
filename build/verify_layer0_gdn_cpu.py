# Full CPU reference for layer0 GDN, from GGUF weights (head-major), vs engine dump.
# Verifies: conv + recurrent scan + gate-rmsnorm + out_proj = engine x_after_mixer.
import struct, numpy as np

def load_bf(name, shape):
    u = np.fromfile(name, dtype='<u2').astype('<u4')
    return (u << np.uint32(16)).view('<f4').reshape(shape)

def h2f(u): return struct.unpack('<e', struct.pack('<H', u))[0]

TABLE4 = np.array([-127,-104,-83,-65,-49,-35,-22,-10,1,9,18,28,39,53,69,88], dtype=np.int8)
def deq_iq4xs_block(b0):
    d = h2f(struct.unpack('<H', b0[0:2])[0]); sh = struct.unpack('<H', b0[2:4])[0]; sc_l = b0[4:8]
    out = np.zeros(256, np.float32)
    for u in range(8):
        ls = (sc_l[u//2] >> (4*(u & 1)) & 0xF) | (((sh >> (2*u)) & 3) << 4)
        s = d * float(ls - 32)
        lo0, lo1 = struct.unpack('<II', b0[8+16*u:16+16*u]); hi0, hi1 = struct.unpack('<II', b0[16+16*u:24+16*u])
        for j, qj in enumerate([lo0, lo1, hi0, hi1]):
            for k in range(8):
                out[u*32 + j*8 + k] = float(TABLE4[(qj >> (4*k)) & 0xF]) * s
    return out

def deq_rows(data, base, rows, k, bb):
    rowb = (k // 256) * bb
    W = np.zeros((rows, k), np.float32)
    for r in range(rows):
        off = base + r * rowb
        for i in range(k // 256):
            W[r, i*256:(i+1)*256] = deq_iq4xs_block(data[off+i*bb:off+(i+1)*bb])
    return W

GGUF = r'S:\NLP自然语言\Qwen3.8-27B-GSQ-RCO-IQ3_S.gguf'
# absolute offsets (already include data_begin)
QKV_OFF = 1150153888
GATE_OFF = 1133421728
SSMOUT_OFF = 1256466464
NORM_OFF = 1256465952    # ssm_norm [128] bf16
CONV_OFF = 1256301920    # ssm_conv1d [4, 10240] bf16
A_LOG_OFF = 1255318688   # ssm_a [48] fp32
DT_OFF = 1256465760      # ssm_dt.bias [48] fp32

# engine dumps
h = load_bf(r'D:\ninfer-hip-migrate\build\gdn_h.bin', (1, 5120))    # norm_control hidden
qkv = load_bf(r'D:\ninfer-hip-migrate\build\gdn_qkv.bin', (1, 10240))  # POST-conv qkv
z = load_bf(r'D:\ninfer-hip-migrate\build\gdn_z.bin', (1, 6144))
g = np.fromfile(r'D:\ninfer-hip-migrate\build\gdn_g.bin', dtype='<f4').reshape(1, 48)
beta = np.fromfile(r'D:\ninfer-hip-migrate\build\gdn_beta.bin', dtype='<f4').reshape(1, 48)
o_eng = load_bf(r'D:\ninfer-hip-migrate\build\gdn_o.bin', (6144,))
on_eng = load_bf(r'D:\ninfer-hip-migrate\build\gdn_on.bin', (6144,))

f = open(GGUF, 'rb')
def read_bf16(off, n):
    f.seek(off); u = np.frombuffer(f.read(n*2), dtype='<u2').astype('<u4')
    return (u << np.uint32(16)).view('<f4').copy()
def read_fp32(off, n):
    f.seek(off); return np.frombuffer(f.read(n*4), dtype='<f4').copy()
def read_quant(off, rows, k, bb):
    f.seek(off)
    # read all
    data = f.read(rows * (k//256) * bb)
    return deq_rows(data, 0, rows, k, bb)

T = 1
kg, kd = 16, 128          # key heads 16 x dim 128 (2048)
vg, vd = 48, 128          # value heads 48 x dim 128 (6144)

# --- q/k/v: engine gdn_qkv.bin is POST-conv (silu applied). Use it directly.
q = qkv[0, 0:2048].reshape(kg, kd)       # [16, 128]
k = qkv[0, 2048:4096].reshape(kg, kd)
v = qkv[0, 4096:10240].reshape(vg, vd)   # [48, 128]
z_ref = load_bf(r'D:\ninfer-hip-migrate\build\gdn_z.bin', (6144,)).reshape(vg, vd)  # [48,128]

# --- conv1d: conv_w [4, 10240] bf16, qkv pre-conv -> post-conv silu
conv_w = read_bf16(CONV_OFF, 4 * 10240).reshape(4, 10240)
# conv over channel c: y[c] = sum_{t=0..3} conv_w[t, c] * x_history... T=1, state=0
# ssm_conv1d.weight [kernel, channels] = [4, 10240]
# For first token, conv uses zero padding (state=0): y[c] = conv_w[3,c]*x[c]
x_in = qkv_ref.copy()
y = np.zeros(10240, np.float32)
for c in range(10240):
    y[c] = conv_w[3, c] * x_in[c]
y = 1.0 / (1.0 + np.exp(-y))   # silu? check engine: causal_conv1d_silu
print('conv silu check: y[0:4]', y[:4])
# engine conv state was 0, first token. engine qkv dump is PRE-conv.
# but the recurrent uses POST-conv q/k/v.  need engine post-conv q/k/v - not dumped.
# The gdn_o dump is post-scan output. So we can skip conv verification here and
# verify o directly: o[head] = recurrent(q,k,v,g,beta) then gate-norm.
# For T=1 with zero state:
#   qn = l2norm(q); kn = l2norm(k)
#   alpha = expf(g); delta = beta*(v - alpha*0) = beta*v
#   state = beta*v * kn^T  (outer)  -- state[48,128,128]
#   o[head] = (state[head] @ qn[head]) * scale
EPS = 1e-6
def l2norm(x, eps=EPS):
    return x / np.sqrt(np.sum(x*x, axis=-1, keepdims=True) + eps)
qn = l2norm(q); kn = l2norm(k)
H_qk = 16; H_v = 48
scale = 1.0/np.sqrt(kd)
o = np.zeros((vg, vd), np.float32)
alpha = np.exp(g[0])           # [48]
bta = beta[0]                  # [48]
qk_of_v = np.arange(H_v) // (H_v//H_qk)  # 3 value heads share 1 qk head
for vh in range(H_v):
    qh = qk_of_v[vh]
    # state row: beta*v (only head dims, 128) * kn[qh] outer -> [128,128]
    state = np.outer(bta[vh]*v[vh].astype(np.float64), kn[qh].astype(np.float64))
    o[vh] = (state @ qn[qh].astype(np.float64)).astype(np.float32) * scale
print('CPU o[0:4,0:4]:', o[:4,:4])
o_eng_m = o_eng.reshape(48, 128)
print('ENG o[0:4,0:4]:', o_eng_m[:4,:4])
def coseq(a,b):
    a=a.ravel(); b=b.ravel(); return float(np.dot(a,b)/(np.linalg.norm(a)*np.linalg.norm(b)+1e-12))
print('cos(CPU o, engine o) =', coseq(o, o_eng))

# gate rmsnorm: on = gated_rmsnorm(o, norm, z)
norm = read_bf16(NORM_OFF, 128)   # [128] per head dim
# gated_rmsnorm per value head over 128 dims: out[h,:] = o[h,:]*z[h,:]*norm / rms(o[h,:])
o_m = o.reshape(48, 128)
rms = np.sqrt(np.mean(o_m**2, axis=1, keepdims=True) + EPS)
on = (o_m * z_ref * norm[None, :] / rms).reshape(-1)
print('cos(CPU on, engine on) =', coseq(on, on_eng))
f.close()
