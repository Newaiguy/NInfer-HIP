# Same-run full GDN layer0 verification: z → gated_rmsnorm(on) → out_proj (x_after_mixer).
# All engine dumps from the 2026-10-16 08:26:34 single run (T=1).
# z_ref = GGUF attn_gate(IQ4_XS) @ h(08:26), on = rmsnorm(o)*norm*silu(z_ref), out = IQ4_XS out_proj @ on + residual
import struct, numpy as np

def load_bf(name):
    u = np.fromfile(name, dtype='<u2').astype('<u4')
    return (u << np.uint32(16)).view('<f4').ravel()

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

def mat_quant(data, base, rows, k, blockbytes, hcol):
    """out[r] = sum_c W_row[r,c]*hcol[c]; data is pre-read bytes, base offset inside."""
    nblk = k // 256; rowb = nblk * blockbytes
    out = np.zeros(rows, np.float32)
    for r in range(rows):
        off = base + r * rowb
        acc = 0.0
        for bb in range(nblk):
            b0 = data[off+bb*blockbytes : off+(bb+1)*blockbytes]
            acc += float(np.dot(deq_iq4xs_block(b0), hcol[bb*256:(bb+1)*256]))
        out[r] = acc
    return out

B = r'D:\ninfer-hip-migrate\build'
h = load_bf(B + r'\gdn_h.bin').reshape(5120)     # norm_control hidden (T=1)
o_eng = load_bf(B + r'\gdn_o.bin').reshape(48, 128)
on_eng = load_bf(B + r'\gdn_on.bin').reshape(6144)
x_before = load_bf(B + r'\gdn_mixer_x_before.bin').reshape(5120)  # residual before linear_add
x_after = load_bf(B + r'\gdn_mixer_x.bin').reshape(5120)          # after linear_add (same file overwritten)

GGUF = r'S:\NLP自然语言\Qwen3.8-27B-GSQ-RCO-IQ3_S.gguf'
# absolute offsets (include data_begin). From verify scripts / forward_gdn.py:
GGUF_GATE = 10994848 + 1122426880   # blk.0.attn_gate IQ4_XS (6144x5120)
GGUF_NORM = 1256465952               # blk.0.ssm_norm [128] bf16
GGUF_OUT  = 1256466464               # blk.0.ssm_out IQ4_XS (5120x6144)? or [6144,5120]? check rows below
f = open(GGUF, 'rb')

# z_ref = gate @ h
f.seek(GGUF_GATE); gate_data = f.read(6144 * 20 * 136)  # 6144 rows, k=5120 -> 20 blocks * 136
z_ref = mat_quant(gate_data, 0, 6144, 5120, 136, h)
z_ref_m = z_ref.reshape(48, 128)

# norm [128] is FP32 (qtype=0) in GGUF
f.seek(GGUF_NORM); norm = np.frombuffer(f.read(128*4), dtype='<f4')

# gated rmsnorm: on[h,d] = o[h,d] * norm[d] * silu(z[h,d]) / rms(o[h,:])
EPS = 1e-6
def silu(x): return x / (1.0 + np.exp(-x))
rms = np.sqrt(np.mean(o_eng.astype(np.float64)**2, axis=1, keepdims=True) + EPS)
on_ref = (o_eng.astype(np.float64) * norm[None, :].astype(np.float64) * silu(z_ref_m).astype(np.float64) / rms).astype(np.float32).ravel()

def coseq(a, b):
    a = a.ravel(); b = b.ravel()
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))

print('z_ref range', z_ref.min(), z_ref.max())
print('cos(on_ref, on_eng) =', coseq(on_ref, on_eng))
on_ref_m = on_ref.reshape(48, 128)
print('on CPU[0:4,0:4]:', on_ref_m[:4,:4])
print('on ENG[0:4,0:4]:', on_eng.reshape(48,128)[:4,:4])

# out_proj: ssm_out weight. Shape from artifact is [5120, 6144] IQ4_XS? forward_gdn used rows=5120? verify
# forward_gdn.py line 145-147: out_off,out_sh = obj_of('text/layers/{layer}/gdn/output'); orow=out_sh[0]
# delta = matmul_quant(out_off, orow, 6144, 136, on[t])  -> rows=orow, k=6144. So out is [orow, 6144].
# Qwen3 GDN out_proj maps on[6144] -> hidden[5120], so orow=5120, k=6144. Check GGUF tensor shape.
f.seek(GGUF_OUT)
# read first few rows to figure shape: assume 5120 rows x (6144/256)*136
out_bytes = f.read(5120 * 24 * 136)  # 5120 rows * 24 blocks * 136
# try rows=5120 first
delta_ref = mat_quant(out_bytes, 0, 5120, 6144, 136, on_ref)
x_after_ref = x_before.astype(np.float32) + delta_ref
print('cos(x_after_ref, x_after) =', coseq(x_after_ref, x_after))
print('x_after CPU[0:8]:', x_after_ref[:8])
print('x_after ENG[0:8]:', x_after[:8])
f.close()
