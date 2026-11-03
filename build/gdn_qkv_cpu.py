"""CPU 参考 layer0 GDN qkv 投影对拍 (weight/000000 IQ4_XS 切片)."""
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
def deq_row(off_row, nblocks):
    vals = np.zeros(nblocks*256, np.float32)
    for bb in range(nblocks):
        b0 = data[HDR+off_row+bb*136 : HDR+off_row+(bb+1)*136]
        vals[bb*256:(bb+1)*256] = deq_iq4xs_block(b0)
    return vals
BASE = 12836608          # weight/000000
NBLK = 5120 // 256       # 20 blocks/row
ROWBYTES = NBLK * 136    # 2720
# 引擎 dump 的 h (norm_control 输出) 与 qkv
u = np.frombuffer(open('build/hidden_t0.bin','rb').read(), dtype='<u2').astype('<u4')
h = (u << np.uint32(16)).view('<f4').reshape(7, 5120)   # [T, d]? 按 ne=[5120,7] 列优先: row-major read 是 [7,5120]
# 确认: dump 是列优先 [5120,7], 连续读得 [7,5120] (每列=一个 token)
qkv_u = np.frombuffer(open('build/gdn_qkv.bin','rb').read(), dtype='<u2').astype('<u4')
qkv = (qkv_u << np.uint32(16)).view('<f4')
qkv = qkv.reshape(7, 10240)   # [T, 10240]
c = 6  # 第 7 个 token
hcol = h[c]
def proj(rows, row0):
    out = np.zeros(rows, np.float32)
    for r in range(rows):
        rowv = deq_row(BASE + (row0+r)*ROWBYTES, NBLK)
        out[r] = np.dot(rowv, hcol)
    return out
print('对拍 col6 (第7 token), 各取 16 行:')
for name, rows, row0 in [('query',2048,0), ('key',2048,2048), ('value',6144,4096)]:
    cpu = proj(16, row0)
    eng = qkv[c][row0:row0+16]
    cos = np.dot(cpu, eng)/(np.linalg.norm(cpu)*np.linalg.norm(eng))
    print(f'{name:6s}: cpu[0:6]={np.round(cpu[:6],3)} | eng[0:6]={np.round(eng[:6],3)} | cos={cos:.6f} | |cpu|max={np.abs(cpu).max():.3f} | |eng|max={np.abs(eng).max():.3f}')
# 再检查 query 的整列误差 (取 200 行)
q0 = proj(200, 0)
print('query[200]: cos=%.6f meandiff=%.4f' % (np.dot(q0,qkv[c][:200])/(np.linalg.norm(q0)*np.linalg.norm(qkv[c][:200])), np.abs(q0-qkv[c][:200]).mean()))

print('--- query 分段 cos (每 512 行) ---')
for seg in range(4):
    rows0 = seg*512
    cpu = proj(512, rows0)
    eng = qkv[c][rows0:rows0+512]
    cos = np.dot(cpu, eng)/(np.linalg.norm(cpu)*np.linalg.norm(eng)+1e-9)
    print(f'  query seg{seg} (rows {rows0}-{rows0+512}): cos={cos:.4f} |cpu|max={np.abs(cpu).max():.2f} |eng|max={np.abs(eng).max():.2f}')
