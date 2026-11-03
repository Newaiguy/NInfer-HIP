# 逐分量对比: CPU 从 embed 重算 layer0 GDN 各中间量, 对照 08:26 同 run 引擎 dump.
# 判定第一个失配分量: h / g / beta / q / k / v / o / on / x_after
import struct, numpy as np, json

ART = r'E:\ninfer-models\qwen3_8_27b_gsq_iq3s.ninfer'
HDR = 249856
data = open(ART, 'rb').read()
with open(ART, 'rb') as f:
    hd = f.read(32); jb = struct.unpack('<Q', hd[8:16])[0]; f.seek(32)
    hdr = json.loads(f.read(jb))
binds = hdr['bindings']
objmap = {o['id']: o for o in hdr['objects']}
def obj_of(bk):
    v = binds[bk]
    if 'parts' in v:
        p = v['parts'][0]; o = objmap[p['object']]
        shape = o['shape']; fmt = o['format']
        row_elems = shape[1]
        start_row = p['range'][0] // row_elems
        nrows = (p['range'][1] - p['range'][0]) // row_elems
        blockbytes = {'gguf_iq4_xs': 136, 'gguf_iq2_xs': 74, 'gguf_iq2_xxs': 66,
                      'gguf_iq2_s': 82}.get(fmt, 0)
        rowbytes = (row_elems // 256) * blockbytes
        return o['offset'] + start_row * rowbytes, (nrows, row_elems), fmt
    o = objmap[v['object']]
    return o['offset'], o['shape'], o['format']

def h2f(u): return struct.unpack('<e', struct.pack('<H', u))[0]
TABLE4 = np.array([-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113], dtype=np.int8)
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
def matmul_quant(off, rows, k, hcol):
    blockbytes = 136; nblk = k // 256
    out = np.zeros(rows, np.float32)
    for r in range(rows):
        rowoff = off + r*nblk*blockbytes; acc = 0.0
        for bb in range(nblk):
            b0 = data[HDR+rowoff+bb*blockbytes : HDR+rowoff+(bb+1)*blockbytes]
            acc += float(np.dot(deq_iq4xs_block(b0), hcol[bb*256:(bb+1)*256]))
        out[r] = acc
    return out

def read_bf16_obj(off, n):
    u = np.frombuffer(data[HDR+off:HDR+off+n*2], dtype='<u2').astype('<u4')
    return (u << np.uint32(16)).view('<f4').copy()
def read_f32_obj(off, n):
    return np.frombuffer(data[HDR+off:HDR+off+n*4], dtype='<f4').copy()
def cos(a, b):
    a = np.asarray(a, np.float64).ravel(); b = np.asarray(b, np.float64).ravel()
    return float(np.dot(a, b)/max(np.sqrt(np.dot(a, a))*np.sqrt(np.dot(b, b)), 1e-30))
def silu(x): return x/(1+np.exp(-x))

B = r'D:\ninfer-hip-migrate\build'
def load_bf(name):
    u = np.fromfile(name, dtype='<u2').astype('<u4')
    return (u << np.uint32(16)).view('<f4').ravel()

# ---- 引擎 08:26 dump ----
h_eng   = load_bf(B + r'\gdn_h.bin').reshape(5120)
g_eng   = np.fromfile(B + r'\gdn_g.bin', dtype='<f4')
beta_eng= np.fromfile(B + r'\gdn_beta.bin', dtype='<f4')
q_eng   = load_bf(B + r'\gdn_q.bin').reshape(2048)
k_eng   = load_bf(B + r'\gdn_k.bin').reshape(2048)
v_eng   = load_bf(B + r'\gdn_v.bin').reshape(6144)
o_eng   = load_bf(B + r'\gdn_o.bin').reshape(6144)
on_eng  = load_bf(B + r'\gdn_on.bin').reshape(6144)
x_after = load_bf(B + r'\gdn_mixer_x.bin').reshape(5120)
x_before= load_bf(B + r'\gdn_mixer_x_before.bin').reshape(5120)

# ---- CPU 从 embed 重算 ----
# embed: layers_fix.bin (08:41 run, 同 ids) - 或直接从 gdn_h 反推? 用 layers_fix dump
D = open('layers_fix.bin','rb').read()
def get_dump(tag, l):
    pos = 0
    while pos+72 <= len(D):
        h2 = struct.unpack('<18i', D[pos:pos+72]); d, ll, tt = h2[15], h2[16], h2[17]
        t2 = D[pos:pos+15].split(b'\0')[0].decode('ascii','replace')
        if t2 == tag and ll == l:
            u = np.frombuffer(D[pos+72:pos+72+d*tt*2], dtype='<u2').astype('<u4')
            return (u << np.uint32(16)).view('<f4').reshape(tt, d).squeeze(0)
        pos += 72 + d*tt*2
    raise KeyError((tag, l))
x1 = get_dump('embed', -1).astype(np.float32)
print('embed vs (x gdn_mixer_x_before = layer0 input)?', cos(x1, x_before))
print('consistency: engine 08:26 h vs 08:41?  layers_fix gdn-in = ', end='')
# layers_fix 里 gdn-in tag 是 mixer 输入(残差 x). 对比 x_before:
xin_layer0 = get_dump('gdn-in', 0)
print(cos(xin_layer0, x_before), ' (should be ~1 if runs deterministic)')

# h
in_off, in_sh, _ = obj_of('text/layers/0/input_norm')
inw = read_bf16_obj(in_off, 5120)
inv = 1.0/np.sqrt(np.mean(x1.astype(np.float64)**2) + 1e-6)
h_cpu = x1.astype(np.float32) * float(inv) * (inw + 1.0)
print('cos(h_cpu, h_eng) =', cos(h_cpu, h_eng))

# q/k/v/z
q_cpu = matmul_quant(obj_of('text/layers/0/gdn/query')[0], 2048, 5120, h_cpu)
k_cpu = matmul_quant(obj_of('text/layers/0/gdn/key')[0], 2048, 5120, h_cpu)
v_cpu = matmul_quant(obj_of('text/layers/0/gdn/value')[0], 6144, 5120, h_cpu)
print('cos(q_cpu, q_eng) =', cos(q_cpu, q_eng))
print('cos(k_cpu, k_eng) =', cos(k_cpu, k_eng))
print('cos(v_cpu, v_eng) =', cos(v_cpu, v_eng))

# conv post -> q/k/v post-conv (gdn_q.bin 是 post-conv? 看 text.cpp: gdn_q.bin dump 在 gdn_projection 之后=post-conv qc)
conv_off, conv_sh, _ = obj_of('text/layers/0/gdn/convolution')
taps, channels = conv_sh[0], conv_sh[1]
cu = np.frombuffer(data[HDR+conv_off:HDR+conv_off+taps*channels*2], dtype='<u2').astype('<u4')
Wc = (cu << np.uint32(16)).view('<f4').reshape(taps, channels)
qkv = np.concatenate([q_cpu, k_cpu, v_cpu])
qkv_c = silu(Wc[3] * qkv).astype(np.float32)
print('cos(qkv_post_cpu[:2048], q_eng) =', cos(qkv_c[:2048], q_eng))
print('cos(qkv_post_cpu[2048:4096], k_eng) =', cos(qkv_c[2048:4096], k_eng))
print('cos(qkv_post_cpu[4096:], v_eng) =', cos(qkv_c[4096:], v_eng))

# g/beta
ap_off, ap_sh, _ = obj_of('text/layers/0/gdn/a_projection')
bp_off, bp_sh, _ = obj_of('text/layers/0/gdn/b_projection')
a_off, a_sh, _ = obj_of('text/layers/0/gdn/a_log')
d_off, d_sh, _ = obj_of('text/layers/0/gdn/dt_bias')
Wa = read_bf16_obj(ap_off, 48*5120).reshape(48, 5120)
Wb = read_bf16_obj(bp_off, 48*5120).reshape(48, 5120)
alog = read_f32_obj(a_off, 48); dtb = read_f32_obj(d_off, 48)
xg = x1.astype(np.float64) * (inw.astype(np.float64)+1.0)
aa = (Wa.astype(np.float64) @ xg) * inv
bb = (Wb.astype(np.float64) @ xg) * inv
softplus = lambda xm: np.log1p(np.exp(-np.abs(xm))) + np.maximum(xm, 0)
g_cpu = -np.exp(alog.astype(np.float64)) * softplus(aa + dtb)
beta_cpu = 1.0/(1.0+np.exp(-bb))
print('cos(g_cpu, g_eng) =', cos(g_cpu, g_eng))
print('cos(beta_cpu, beta_eng) =', cos(beta_cpu, beta_eng))

# scan
T2, Dd, Hq, Hv = 1, 128, 16, 48
qm = qkv_c[:2048].reshape(Hq, Dd); km = qkv_c[2048:4096].reshape(Hq, Dd); vm = qkv_c[4096:].reshape(Hv, Dd)
scale = 1.0/np.sqrt(Dd); EPS = 1e-6
def l2norm(xm): return xm/np.sqrt((xm*xm).sum(axis=-1, keepdims=True)+EPS)
kn = l2norm(km.astype(np.float64)); qn = l2norm(qm.astype(np.float64))
o_cpu = np.zeros((Hv, Dd), np.float32)
for vh in range(Hv):
    qh = vh//(Hv//Hq)
    alpha = float(np.exp(g_cpu[vh])); bta = float(beta_cpu[vh])
    state = np.outer(bta*vm[vh].astype(np.float64), kn[qh])
    o_cpu[vh] = (state @ qn[qh]).astype(np.float32) * scale
print('cos(o_cpu, o_eng) =', cos(o_cpu, o_eng))
o_engm = o_eng.reshape(Hv, Dd)

# gated rmsnorm
n_off, n_sh, _ = obj_of('text/layers/0/gdn/norm')
normw = read_bf16_obj(n_off, Dd)
inv2 = 1.0/np.sqrt(np.mean(o_engm.astype(np.float64)**2, axis=1, keepdims=True)+1e-6)
# z: 引擎 08:22 z (可能不同run); CPU z
z_off, z_sh, _ = obj_of('text/layers/0/gdn/z')
z_cpu = matmul_quant(z_off, 6144, 5120, h_cpu).reshape(Hv, Dd)
on_cpu = (o_engm.astype(np.float64)*inv2*normw[None,:].astype(np.float64)*silu(z_cpu).astype(np.float64)).astype(np.float32).ravel()
print('cos(on_cpu(z_cpu), on_eng) =', cos(on_cpu, on_eng))
# 用引擎 z? 引擎 z 08:22 可能不同, 试打印 cos(z_cpu, z_eng)
z_eng = load_bf(B + r'\gdn_z.bin').reshape(6144)
print('cos(z_cpu, z_eng) =', cos(z_cpu, z_eng))
on_cpu_zeng = (o_engm.astype(np.float64)*inv2*normw[None,:].astype(np.float64)*silu(z_eng.reshape(Hv,Dd)).astype(np.float64)).astype(np.float32).ravel()
print('cos(on_cpu(z_eng), on_eng) =', cos(on_cpu_zeng, on_eng))

# out_proj
out_off, out_sh, _ = obj_of('text/layers/0/gdn/output')
delta = matmul_quant(out_off, 5120, 6144, on_cpu_zeng)
x_after_cpu = x_before.astype(np.float32) + delta
print('cos(x_after_cpu, x_after) =', cos(x_after_cpu, x_after))