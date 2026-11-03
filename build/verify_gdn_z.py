# Decisive check: is engine z output equal to GGUF attn_gate (original row order) @ h,
# or artifact z-slice (permuted rows) @ h?
import struct, numpy as np, hashlib

def load_bf(name):
    u = np.fromfile(name, dtype='<u2').astype('<u4')
    return (u << np.uint32(16)).view('<f4')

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

def mat_quant_stream(data, base, rows, k, blockbytes, h):
    """out[r] = sum_c W_row[r,c] * h[c] for rows rows, k cols."""
    nblk = k // 256
    rowb = nblk * blockbytes
    out = np.zeros((rows, h.shape[1]), np.float32)
    for r in range(rows):
        off = base + r * rowb
        acc = np.zeros(h.shape[1], np.float32)
        for bb in range(nblk):
            b0 = data[off+bb*blockbytes : off+(bb+1)*blockbytes]
            acc += np.dot(deq_iq4xs_block(b0), h[bb*256:(bb+1)*256])
        out[r] = acc
    return out

# engine dumps
h = load_bf(r'D:\ninfer-hip-migrate\build\gdn_h.bin').reshape(5120, 7)
z_eng = load_bf(r'D:\ninfer-hip-migrate\build\gdn_z.bin').reshape(6144, 7)
print('h range', h.min(), h.max(), 'z_eng range', z_eng.min(), z_eng.max())

GGUF = r'S:\NLP自然语言\Qwen3.8-27B-GSQ-RCO-IQ3_S.gguf'
GGUF_GATE = 10994848 + 1122426880   # blk.0.attn_gate IQ4_XS offset
ROW = 20 * 136  # 2720
g = open(GGUF,'rb')
g.seek(GGUF_GATE)
gate_data = g.read(6144 * ROW)  # 16.7 MB

z_gguf = mat_quant_stream(gate_data, 0, 6144, 5120, 136, h)
def coseq(a, b):
    a = a.ravel(); b = b.ravel()
    return float(np.dot(a,b)/(np.linalg.norm(a)*np.linalg.norm(b)+1e-12))
print('cos(engine z, GGUF attn_gate @ h) =', coseq(z_gguf, z_eng))
print('maxdiff =', float(np.max(np.abs(z_gguf - z_eng))))

# Now artifact z slice (permuted)
ART = r'E:\ninfer-models\qwen3_8_27b_gsq_iq3s.ninfer'
ART_HDR = 249856
ART_BASE = 12836608  # weight/000000
with open(ART,'rb') as f:
    f.seek(ART_HDR + ART_BASE + 10240*ROW)
    z_art_data = f.read(6144 * ROW)
z_art = mat_quant_stream(z_art_data, 0, 6144, 5120, 136, h)
print('cos(engine z, ARTIFACT z-slice @ h) =', coseq(z_art, z_eng))
print('maxdiff =', float(np.max(np.abs(z_art - z_eng))))

# And artifact z in GGUF permuted order (un-permute then matmul)
def unpermute(z_art_rows):
    zr = np.zeros_like(z_art_rows)
    for r in range(6144):
        gr = (r % 128) + 2048 * ((r // 128) % 3) + 128 * (r // 384)
        zr[gr] = z_art_rows[r]
    return zr
z_art_unperm = unpermute(z_art)
print('cos(engine z, unpermuted-artifact @ h) =', coseq(z_art_unperm, z_eng))