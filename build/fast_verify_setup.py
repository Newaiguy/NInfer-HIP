# 快速 CPU 全链：向量化反量化权重矩阵（一次 dequant 整行），替代逐行 loop
# 对比引擎 final_hidden（layer_l13.bin）
import numpy as np, struct, os, time
os.chdir('D:/ninfer-hip-migrate/build')
exec(open('layer_bisect.py').read().split('if __name__')[0])
silu = lambda x: x/(1+np.exp(-x))
attn = {3,7,11,15,19,23,27,31,35,39,43,47,51,55,59,63}

iq1m_tbl = np.frombuffer(open('iq1s_grid.bin','rb').read(), dtype='<i1').reshape(2048,8).astype(np.float32)
def deq_iq1m_block(b0):
    sc = np.frombuffer(b0[48:56], dtype='<u2')
    su = (sc[0]>>12)|((sc[1]>>8)&0xF0)|((sc[2]>>4)&0xF00)|(sc[3]&0xF000)
    d = struct.unpack('<e', struct.pack('<H', su))[0]
    out = np.zeros(256, np.float32); qs = b0[0:32]; qh = b0[32:48]; y = 0
    for ib in range(8):
        dl1 = d*(2*((sc[ib//2]>>(6*(ib%2)+0))&0x7)+1)
        dl2 = d*(2*((sc[ib//2]>>(6*(ib%2)+3))&0x7)+1)
        qb = qs[4*ib:4*ib+4]; hb = qh[2*ib:2*ib+2]
        idx = [qb[0]|((hb[0]<<8)&0x700), qb[1]|((hb[0]<<4)&0x700), qb[2]|((hb[1]<<8)&0x700), qb[3]|((hb[1]<<4)&0x700)]
        dlt = [(-0.125 if (hb[0]&0x08) else 0.125), (-0.125 if (hb[0]&0x80) else 0.125), (-0.125 if (hb[1]&0x08) else 0.125), (-0.125 if (hb[1]&0x80) else 0.125)]
        for l in range(2): out[y:y+8] = dl1*(iq1m_tbl[idx[l]]+dlt[l]); y += 8
        for l in range(2,4): out[y:y+8] = dl2*(iq1m_tbl[idx[l]]+dlt[l]); y += 8
    return out
DEQF['gguf_iq1_m'] = deq_iq1m_block
BB['gguf_iq1_m'] = 56

def dequant_all(off, rows, k, fmt):
    """反量化整个矩阵 [rows, k] -> float32 (向量化块级)"""
    bpb = BB[fmt]; deqfn = DEQF[fmt]
    nblk = k // 256
    rb = nblk * bpb
    M = np.zeros((rows, k), np.float32)
    for r in range(rows):
        base = HDR + off + r*rb
        cols = []
        for bb in range(nblk):
            b0 = data[base+bb*bpb : base+(bb+1)*bpb]
            cols.append(deqfn(b0))
        M[r] = np.concatenate(cols)
    return M

def matmul_fast(off, rows, k, fmt, h):
    bpb = BB[fmt]; deqfn = DEQF[fmt]
    nblk = k // 256; rb = nblk * bpb
    out = np.zeros(rows, np.float32)
    for r in range(rows):
        base = HDR + off + r*rb
        acc = 0.0
        for bb in range(nblk):
            b0 = data[base+bb*bpb : base+(bb+1)*bpb]
            acc += float(np.dot(deqfn(b0), h[bb*256:(bb+1)*256]))
        out[r] = acc
    return out

# 缓存整个矩阵? 太占内存 (each 10240x5120 float = 210MB; gate 17408x5120 = 357MB)
# 改为直接算 per-layer 投影（逐个矩阵，用后释放）

def gdn_delta_fast(x, layer):
    k = 5120
    in_off,_,_ = obj_of(f'text/layers/{layer}/input_norm'); inw = read_bf16_obj(in_off, k)
    inv = 1.0/np.sqrt(np.mean(x.astype(np.float64)**2)+1e-6)
    h = (x.astype(np.float32)*float(inv)*(inw+1.0)).astype(np.float32)
    q = matmul_fast(*obj_of(f'text/layers/{layer}/gdn/query')[:3], h)  # hmm obj_of returns (off,shape,fmt)
    return 0

# 直接逐层调用 matmul_quant（已有），但用时间profile看哪层慢
# 先只跑 layer50 (GDN) 的单层验证已做过; 关键: CPU 全链最终 hidden vs engine final_hidden
# 采用"引擎接力"方式: 从 embed 出发, CPU 算每层 mixer+mlp, 对比 engine 每层输出
# 每层 GPU 已 dump, CPU 逐层 matmul_quant (慢), 但只需 token0
def get0(tag, l):
    d, t, p = RECS[(tag, l)]
    u = np.frombuffer(D[p:p+d*t*2], dtype='<u2').astype('<u4')
    return (u << np.uint32(16)).view('<f4').reshape(t, d)
print('setup ok')