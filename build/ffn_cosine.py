"""layer0 ffn 对拍: 复用 cpu_ffn_ref 的数学, 输出 cosine/误差统计."""
import struct, numpy as np, importlib.util
spec = importlib.util.spec_from_file_location("ref", "build/cpu_ffn_ref.py")
# 只复用函数, 不执行主流程: 手动搬运 deq 数学
ART = r'E:\ninfer-models\qwen3_8_27b_gsq_iq3s.ninfer'
DUMP = 'build/layers_dump.bin'
HDR_OFF = 249856
data = open(ART,'rb').read()
iq2s   = [int(x) for x in np.frombuffer(open('build/iq2s_grid.bin','rb').read(), dtype='<u8')]
iq2xs  = [int(x) for x in np.frombuffer(open('build/iq2xs_grid.bin','rb').read(), dtype='<u8')]
iq2xxs = [int(x) for x in np.frombuffer(open('build/iq2xxs_grid.bin','rb').read(), dtype='<u8')]
def neg_bytes(g32, bits):
    ones = ((bits & 0xF) * 0x00204081) & 0x01010101
    r = ((g32 ^ (ones * 0xFF)) + ones) & 0xFFFFFFFF
    return [(r >> (8*e)) & 0xFF for e in range(4)]
def h2f(u): return struct.unpack('<e', struct.pack('<H', u))[0]
def deq_iq2s_block(b0):
    d = h2f(struct.unpack('<H', b0[0:2])[0]); out = np.zeros(256, np.float32)
    for u in range(8):
        sc = b0[74+u]; f0 = d*(0.5+float(sc & 0xF))*0.25; f1 = d*(0.5+float(sc >> 4))*0.25
        qs = struct.unpack('<I', b0[2+4*u:6+4*u])[0]; sg = struct.unpack('<I', b0[34+4*u:38+4*u])[0]; qh = b0[66+u]
        base = u*32
        for l in range(4):
            idx = ((qs >> (8*l)) & 0xFF) | ((qh << (8-2*l)) & 0x300)
            g = iq2s[idx]; gx = g & 0xFFFFFFFF; gy = g >> 32
            w0 = neg_bytes(gx, (sg >> (8*l)) & 0xFF); w1 = neg_bytes(gy, (sg >> (8*l+4)) & 0xFF)
            y = base + 8*l
            for e in range(4):
                a = w0[e]; out[y+e] = float(a if a<128 else a-256)*f0
                a = w1[e]; out[y+4+e] = float(a if a<128 else a-256)*f1
    return out
def deq_iq2xs_block(b0):
    d = h2f(struct.unpack('<H', b0[0:2])[0]); out = np.zeros(256, np.float32)
    for u in range(8):
        sc = b0[66+u]; f0 = d*(0.5+float(sc & 0xF))*0.25; f1 = d*(0.5+float(sc >> 4))*0.25
        q01 = struct.unpack('<I', b0[2+8*u:6+8*u])[0]; q23 = struct.unpack('<I', b0[6+8*u:10+8*u])[0]
        base = u*32
        for l in range(4):
            q = ((q01 if l<2 else q23) >> (16*(l&1))) & 0xFFFF
            g = iq2xs[q & 511]; gx = g & 0xFFFFFFFF; gy = g >> 32
            sg = q >> 9; sgx = sg ^ ((sg.bit_count() & 1) << 7)
            w0 = neg_bytes(gx, sgx); w1 = neg_bytes(gy, sgx >> 4)
            y = base + 8*l
            for e in range(4):
                a = w0[e]; out[y+e] = float(a if a<128 else a-256)*f0
                a = w1[e]; out[y+4+e] = float(a if a<128 else a-256)*f1
    return out
def deq_iq2xxs_block(b0):
    d = h2f(struct.unpack('<H', b0[0:2])[0]); out = np.zeros(256, np.float32)
    for u in range(8):
        idx = struct.unpack('<I', b0[2+8*u:6+8*u])[0]; aux = struct.unpack('<I', b0[6+8*u:10+8*u])[0]
        f0 = d*(0.5+float(aux >> 28))*0.25; base = u*32
        for l in range(4):
            g = iq2xxs[(idx >> (8*l)) & 0xFF]; gx = g & 0xFFFFFFFF; gy = g >> 32
            sg = (aux >> (7*l)) & 0x7F; sgx = sg ^ ((sg.bit_count() & 1) << 7)
            w0 = neg_bytes(gx, sgx); w1 = neg_bytes(gy, sgx >> 4)
            y = base + 8*l
            for e in range(4):
                a = w0[e]; out[y+e] = float(a if a<128 else a-256)*f0
                a = w1[e]; out[y+4+e] = float(a if a<128 else a-256)*f0
    return out
def deq_matmul(off, rows, k, qtype, blockbytes, col):
    blocks_per_row = k // 256; out = np.zeros(rows, np.float32)
    for r in range(rows):
        rowoff = off + r * blocks_per_row * blockbytes; acc = 0.0
        for bb in range(blocks_per_row):
            b0 = data[HDR_OFF+rowoff + bb*blockbytes : HDR_OFF+rowoff + (bb+1)*blockbytes]
            if qtype == 'iq2s': v = deq_iq2s_block(b0)
            elif qtype == 'iq2xs': v = deq_iq2xs_block(b0)
            elif qtype == 'iq2xxs': v = deq_iq2xxs_block(b0)
            acc += np.dot(v, col[bb*256:(bb+1)*256])
        out[r] = acc
    return out
def read_bf16(off, n):
    u = np.frombuffer(data[HDR_OFF+off:HDR_OFF+off+n*2], dtype='<u2').astype('<u4')
    return (u << np.uint32(16)).view('<f4').copy()
# dump 解析
D = open(DUMP,'rb').read(); pos=0; recs=[]
while pos+72 <= len(D):
    hdr = struct.unpack('<18i', D[pos:pos+72])
    d,l,t = hdr[15],hdr[16],hdr[17]
    tag = D[pos:pos+15].split(b'\x00')[0].decode('ascii','replace')
    recs.append((tag,d,l,t,pos+72)); pos = 72 + d*t*2 + pos+72-72
    pos = pos  # 已含 payload
# 修正 pos 步长
recs=[]; pos=0
while pos+72 <= len(D):
    hdr = struct.unpack('<18i', D[pos:pos+72]); d,l,t = hdr[15],hdr[16],hdr[17]
    tag = D[pos:pos+15].split(b'\x00')[0].decode('ascii','replace')
    recs.append((tag,d,l,t,pos+72)); pos += 72 + d*t*2
def get(tag, layer):
    for r in recs:
        if r[0]==tag and r[2]==layer: return r
def colvals(rec, c):
    tag,d,l,t,payload = rec
    u = np.frombuffer(D[payload:payload+d*t*2], dtype='<u2').astype('<u4')
    v = (u << np.uint32(16)).view('<f4')
    return v[c*d:(c+1)*d]
x = colvals(get('gdn',0), 6)
pan = read_bf16(4252566016, 5120)
eps = 1e-6
inv = 1.0/np.sqrt(np.mean(x.astype(np.float64)**2) + eps)
h = x.astype(np.float32) * inv * (pan + 1.0)
gate = deq_matmul(4252576256, 17408, 5120, 'iq2xs', 74, h)
up   = deq_matmul(4278340096, 17408, 5120, 'iq2xxs', 66, h)
mid  = (gate/(1+np.exp(-gate)))*up
down = deq_matmul(4301318656, 5120, 17408, 'iq2s', 82, mid)
y = x + down
eng_y = colvals(get('mlp',0), 6)
cos = np.dot(y, eng_y)/(np.linalg.norm(y)*np.linalg.norm(eng_y))
print('layer0 ffn 对拍 col6:')
print('  engine|y|max=%.3f  cpu|y|max=%.3f' % (np.abs(eng_y).max(), np.abs(y).max()))
print('  cosine=%.6f' % cos)
print('  diffmax=%.4f  meandiff=%.4f' % (np.abs(y-eng_y).max(), np.abs(y-eng_y).mean()))
print('  engine y[0:8] =', np.round(eng_y[:8],4))
print('  cpu    y[0:8] =', np.round(y[:8],4))
# 相对误差 top10 维度
rel = np.abs(y-eng_y)/ (np.abs(eng_y)+1e-3)
idx = np.argsort(rel)[-8:][::-1]
print('  最大相对误差维度:', idx, 'engine:', np.round(eng_y[idx],3), 'cpu:', np.round(y[idx],3))
