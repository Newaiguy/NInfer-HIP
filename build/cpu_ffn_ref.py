"""CPU reference for layer-0 FFN (SwiGLU) — 一次性诊断脚本, 不入库. 对拍引擎 mlp dump."""
import struct, numpy as np, sys

ART = r'E:\ninfer-models\qwen3_8_27b_gsq_iq3s.ninfer'
DUMP = 'build/layers_dump.bin'
HDR_OFF = 249856

# ---- tables ----
iq2s   = [int(x) for x in np.frombuffer(open('build/iq2s_grid.bin','rb').read(), dtype='<u8')]
iq2xs  = [int(x) for x in np.frombuffer(open('build/iq2xs_grid.bin','rb').read(), dtype='<u8')]
iq2xxs = [int(x) for x in np.frombuffer(open('build/iq2xxs_grid.bin','rb').read(), dtype='<u8')]

def neg_bytes(g32, bits):
    ones = ((bits & 0xF) * 0x00204081) & 0x01010101
    r = ((g32 ^ (ones * 0xFF)) + ones) & 0xFFFFFFFF
    return [(r >> (8*e)) & 0xFF for e in range(4)]

def h2f(u): return struct.unpack('<e', struct.pack('<H', u))[0]

def deq_iq2s_block(b0):            # 256 vals, 82 bytes
    d = h2f(struct.unpack('<H', b0[0:2])[0])
    out = np.zeros(256, np.float32)
    for u in range(8):
        sc = b0[74+u]
        f0 = d*(0.5+float(sc & 0xF))*0.25
        f1 = d*(0.5+float(sc >> 4))*0.25
        qs = struct.unpack('<I', b0[2+4*u:6+4*u])[0]
        sg = struct.unpack('<I', b0[34+4*u:38+4*u])[0]
        qh = b0[66+u]
        base = u*32
        for l in range(4):
            idx = ((qs >> (8*l)) & 0xFF) | ((qh << (8-2*l)) & 0x300)
            g = iq2s[idx]; gx = g & 0xFFFFFFFF; gy = g >> 32
            w0 = neg_bytes(gx, (sg >> (8*l)) & 0xFF)
            w1 = neg_bytes(gy, (sg >> (8*l+4)) & 0xFF)
            y = base + 8*l
            for e in range(4):
                a = w0[e]; out[y+e] = float(a if a<128 else a-256)*f0
                a = w1[e]; out[y+4+e] = float(a if a<128 else a-256)*f1
    return out

def deq_iq2xs_block(b0):           # 256 vals, 74 bytes
    d = h2f(struct.unpack('<H', b0[0:2])[0])
    out = np.zeros(256, np.float32)
    for u in range(8):
        sc = b0[66+u]
        f0 = d*(0.5+float(sc & 0xF))*0.25
        f1 = d*(0.5+float(sc >> 4))*0.25
        q01 = struct.unpack('<I', b0[2+8*u:6+8*u])[0]
        q23 = struct.unpack('<I', b0[6+8*u:10+8*u])[0]
        base = u*32
        for l in range(4):
            q = ((q01 if l<2 else q23) >> (16*(l&1))) & 0xFFFF
            g = iq2xs[q & 511]; gx = g & 0xFFFFFFFF; gy = g >> 32
            sg = q >> 9
            sgx = sg ^ ((bin(sg).count('1') & 1) << 7)
            w0 = neg_bytes(gx, sgx)
            w1 = neg_bytes(gy, sgx >> 4)
            y = base + 8*l
            for e in range(4):
                a = w0[e]; out[y+e] = float(a if a<128 else a-256)*f0
                a = w1[e]; out[y+4+e] = float(a if a<128 else a-256)*f1
    return out

def deq_iq2xxs_block(b0):          # 256 vals, 66 bytes
    d = h2f(struct.unpack('<H', b0[0:2])[0])
    out = np.zeros(256, np.float32)
    for u in range(8):
        idx = struct.unpack('<I', b0[2+8*u:6+8*u])[0]
        aux = struct.unpack('<I', b0[6+8*u:10+8*u])[0]
        f0 = d*(0.5+float(aux >> 28))*0.25
        base = u*32
        for l in range(4):
            g = iq2xxs[((idx >> (8*l)) & 0xFF)]
            gx = g & 0xFFFFFFFF; gy = g >> 32
            sg = (aux >> (7*l)) & 0x7F
            sgx = sg ^ ((bin(sg).count('1') & 1) << 7)
            w0 = neg_bytes(gx, sgx)
            w1 = neg_bytes(gy, sgx >> 4)
            y = base + 8*l
            for e in range(4):
                a = w0[e]; out[y+e] = float(a if a<128 else a-256)*f0
                a = w1[e]; out[y+4+e] = float(a if a<128 else a-256)*f0
    return out

def deq_matmul(data, off, rows, k, qtype, blocksize, blockbytes, col=None):
    """GGUF linear: out[j] = deq(row j) . h_col. rows x k, row = (k/256) blocks."""
    blocks_per_row = k // 256
    out = np.zeros(rows, np.float32)
    # 只 dot 一列(第 col 个),省内存
    for r in range(rows):
        rowoff = off + r * blocks_per_row * blockbytes
        acc = 0.0
        for bb in range(blocks_per_row):
            b0 = data[HDR_OFF+rowoff + bb*blockbytes : HDR_OFF+rowoff + (bb+1)*blockbytes]
            if qtype == 'iq2s': v = deq_iq2s_block(b0)
            elif qtype == 'iq2xs': v = deq_iq2xs_block(b0)
            elif qtype == 'iq2xxs': v = deq_iq2xxs_block(b0)
            acc += np.dot(v, col[bb*256:(bb+1)*256])
        out[r] = acc
    return out

data = open(ART,'rb').read()

# 读 dump 记录
def read_recs():
    pos = 0; recs = {}
    while pos + 72 <= len(open(DUMP,'rb').read()):
        pass
    return None
D = open(DUMP,'rb').read()
pos = 0; recs = []
while pos + 72 <= len(D):
    hdr = struct.unpack('<18i', D[pos:pos+72])
    d, layer, t = hdr[15], hdr[16], hdr[17]
    tag = D[pos:pos+15].split(b'\x00')[0].decode('ascii','replace')
    payload = pos + 72; n = d*t
    recs.append((tag, d, layer, t, payload))
    pos = payload + n*2
def get(tag, layer):
    for r in recs:
        if r[0]==tag and r[2]==layer: return r
g0 = get('gdn', 0); m0 = get('mlp', 0)
assert g0 and m0
# col6 (第7个 token) 的 hidden
def colvals(rec, c):
    tag,d,layer,t,payload = rec
    u = np.frombuffer(D[payload:payload+d*t*2], dtype='<u2').astype('<u4')
    v = (u << np.uint32(16)).view('<f4')
    return v[c*d:(c+1)*d]
x = colvals(g0, 6)                       # layer0 mixer 后 x (mlp 输入)
eng_y = colvals(m0, 6)                   # 引擎 mlp 后 x

# rmsnorm offset: y = x/sqrt(mean(x^2)+eps) * (w+1)
def read_bf16(off, n):
    u = np.frombuffer(data[HDR_OFF+off:HDR_OFF+off+n*2], dtype='<u2').astype('<u4')
    return (u << np.uint32(16)).view('<f4').copy()
pan = read_bf16(4252566016, 5120)
eps = 1e-6
mean_sq = np.mean(x.astype(np.float64)**2)
inv = 1.0/np.sqrt(mean_sq + eps)
h = x.astype(np.float32) * inv * (pan + 1.0)
print('rmsnorm ok: |h|max=%.3f mean(h)=%.4f' % (np.abs(h).max(), h.mean()))

# gate/up
gate = deq_matmul(data, 4252576256, 17408, 5120, 'iq2xs', 256, 74, col=h)
print('gate ok: |gate|max=%.3f' % np.abs(gate).max())
up = deq_matmul(data, 4278340096, 17408, 5120, 'iq2xxs', 256, 66, col=h)
print('up ok: |up|max=%.3f' % np.abs(up).max())
mid = (gate/(1+np.exp(-gate)))*up        # silu(gate)*up
print('mid: |mid|max=%.3f' % np.abs(mid).max())
down = deq_matmul(data, 4301318656, 5120, 17408, 'iq2s', 256, 82, col=mid)
print('down ok: |down|max=%.3f' % np.abs(down).max())
y = x + down

# 对比引擎
print('--- layer0 ffn 对拍 (col6 token) ---')
print('engine y[0:8] :', np.round(eng_y[:8],4))
print('cpu    y[0:8] :', np.round(y[:8],4))
print('engine |y|max = %.3f | cpu |y|max = %.3f' % (np.abs(eng_y).max(), np.abs(y).max()))
print('diff max = %.4f' % np.abs(eng_y - y).max())
np.save('build/cpu_ffn_y.npy', y)