# CPU 参考: layer0 GDN linear_add = x + out_proj(on)
# out_proj weight [5120,6144] IQ4_XS, 行 5120, 列 6144. GGUF IQ4_XS 行字节 = k/256*136? no:
#   block 覆盖 256 列 * 136B; 行数 5120, 列 6144 -> 每行 24 blocks, ROWBYTES = 24*136 = 3264
# on_full [6144,7] 布局: on view {128,48,7} row-major -> 元素 (d,h,t) at d+128*(h+48*t)
#   linear_add 输入 on.view({value_width=6144, T}) -> 元素 (c,t) at c + 6144*t  (t 最外)
#   -> on_full 线性序 = [t0 全部 6144][t1 全部 6144]... = reshape(T,6144)
# x_before [5120,7] row-major [t][d]; x_after = x_before + on @ W^T
import struct, numpy as np
HDR = 249856
ART = r'E:\ninfer-models\qwen3_8_27b_gsq_iq3s.ninfer'
data = open(ART,'rb').read()
TABLE = np.array([-127,-104,-83,-65,-49,-35,-22,-10,1,9,18,28,39,53,69,88], dtype=np.int8)
def h2f(u): return struct.unpack('<e', struct.pack('<H', u))[0]
def deq_iq4xs_block(b0):
    d = h2f(struct.unpack('<H', b0[0:2])[0])
    sh = struct.unpack('<H', b0[2:4])[0]
    sc_l = b0[4:8]
    out = np.zeros(256, np.float32)
    for u in range(8):
        ls = (sc_l[u//2] >> (4*(u&1)) & 0xF) | (((sh >> (2*u)) & 3) << 4)
        s = d * float(ls - 32)
        lo0, lo1 = struct.unpack('<II', b0[8+16*u:16+16*u])
        hi0, hi1 = struct.unpack('<II', b0[16+16*u:24+16*u])
        qs = [lo0, lo1, hi0, hi1]
        base = u*32
        for j in range(4):
            qj = qs[j]
            for k in range(8):
                out[base + j*8 + k] = float(TABLE[(qj >> (4*k)) & 0xF]) * s
    return out
def bf(u): return (u.astype('<u4')<<np.uint32(16)).view('<f4')
def load_bf(name, count=None):
    u=np.frombuffer(open(name,'rb').read(),dtype='<u2')
    return bf(u[:count] if count else u)

OUT_BASE = 4235854336 - 0  # relative to payload; object offset absolute in payload
# object offset 4235854336 是相对 payload 起点的 offset? 查看 artifacts: objects offset 是相对 payload。
NBLK = 6144 // 256      # 24 blocks/row
ROWBYTES = NBLK * 136   # 3264
T = 7
on = load_bf('gdn_on_full.bin').reshape(T, 6144)     # [t][c]
x_before = load_bf('gdn_mixer_x_before.bin').reshape(T, 5120)  # [t][d]
x_after  = load_bf('gdn_mixer_x.bin').reshape(T, 5120)
def deq_row(row):
    vals = np.zeros(6144, np.float32)
    off = OUT_BASE + row*ROWBYTES
    for bb in range(NBLK):
        b0 = data[HDR+off+bb*136 : HDR+off+(bb+1)*136]
        vals[bb*256:(bb+1)*256] = deq_iq4xs_block(b0)
    return vals
def cos(a,b):
    a=a.ravel().astype(np.float64);b=b.ravel().astype(np.float64)
    return float(np.dot(a,b)/max(np.sqrt(np.dot(a,a))*np.sqrt(np.dot(b,b)),1e-30))
# 只取少量行做全 token 对拍 (CPU 反量化 5120 行 * 6144 列太慢; 取 64 行)
rows = 64
for t in (0, 6):
    cpu = np.zeros((rows,), np.float32)
    for r in range(rows):
        wrow = deq_row(r)
        cpu[r] = np.dot(wrow, on[t])
    got = x_after[t][:rows] - x_before[t][:rows]
    c = cos(got, cpu)
    print(f't={t} rows={rows}: cos={c:.6f} |got|max={np.abs(got).max():.4f} |cpu|max={np.abs(cpu).max():.4f}')
    print('  got[0:6]=%s' % np.round(got[:6],4))
    print('  cpu[0:6]=%s' % np.round(cpu[:6],4))