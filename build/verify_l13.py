# layer13 半链 CPU 验证：输入=引擎 mlp[12] 输出，CPU 算 layer13 GDN+FFN，对比引擎
# 关键：补 IQ1_M 反量化（mlp/gate）
import struct, numpy as np, json

ART = r'E:\ninfer-models\qwen3_8_27b_gsq_iq3s.ninfer'
DUMP = 'D:/ninfer-hip-migrate/build/layer_l13.bin'
HDR = 249856
data = open(ART, 'rb').read()
D = open(DUMP, 'rb').read()

with open(ART, 'rb') as f:
    hd = f.read(32); jb = struct.unpack('<Q', hd[8:16])[0]; f.seek(32)
    hdr = json.loads(f.read(jb))
binds = hdr['bindings']
objmap = {o['id']: o for o in hdr['objects']}

def h2f(u): return struct.unpack('<e', struct.pack('<H', u))[0]
def cos(a,b):
    a=np.asarray(a,np.float64).ravel(); b=np.asarray(b,np.float64).ravel()
    return float(np.dot(a,b)/max(np.linalg.norm(a)*np.linalg.norm(b),1e-30))
def bf16_to_f32(buf):
    u=np.frombuffer(buf,dtype='<u2').astype('<u4'); return (u<<np.uint32(16)).view('<f4')
silu = lambda x: x/(1+np.exp(-x))

BB = {'gguf_iq4_xs':136,'gguf_iq2_xs':74,'gguf_iq2_xxs':66,'gguf_iq2_s':82,
      'gguf_iq3_xxs':98,'gguf_iq3_s':110,'gguf_q4_k':144,'gguf_q2_k':84,
      'gguf_iq1_m':56}
iq2s = [int(x) for x in np.frombuffer(open('D:/ninfer-hip-migrate/build/iq2s_grid.bin','rb').read(), dtype='<u8')]
iq2xs = [int(x) for x in np.frombuffer(open('D:/ninfer-hip-migrate/build/iq2xs_grid.bin','rb').read(), dtype='<u8')]
iq2xxs = [int(x) for x in np.frombuffer(open('D:/ninfer-hip-migrate/build/iq2xxs_grid.bin','rb').read(), dtype='<u8')]
iq3xxs = [int(x) for x in np.frombuffer(open('D:/ninfer-hip-migrate/build/iq3xxs_grid.bin','rb').read(), dtype='<u8')]
iq3s = [int(x) for x in np.frombuffer(open('D:/ninfer-hip-migrate/build/iq3s_grid.bin','rb').read(), dtype='<u8')]
def grid_bytes(g):
    return np.array([(g>>(8*k))&0xFF for k in range(4)], dtype=np.int32)
def ksigns(b):
    return np.array([-1.0 if (b&(1<<j)) else 1.0 for j in range(8)], dtype=np.float32)

def deq_iq1m_block(b0):
    """IQ1_M 256-elem block, 56 bytes (official ggml-cuda dequantize_row_iq1_m)"""
    sc = np.frombuffer(b0[48:56], dtype='<u2')
    su = (sc[0]>>12)|((sc[1]>>8)&0xF0)|((sc[2]>>4)&0xF00)|(sc[3]&0xF000)
    d = h2f(su)
    out = np.zeros(256, np.float32)
    qs = b0[0:32]; qh = b0[32:48]; y = 0
    for ib in range(8):
        dl1 = d*(2*((sc[ib//2]>>(6*(ib%2)+0))&0x7)+1)
        dl2 = d*(2*((sc[ib//2]>>(6*(ib%2)+3))&0x7)+1)
        qb = qs[4*ib:4*ib+4]; hb = qh[2*ib:2*ib+2]
        idx = [qb[0]|((hb[0]<<8)&0x700), qb[1]|((hb[0]<<4)&0x700),
               qb[2]|((hb[1]<<8)&0x700), qb[3]|((hb[1]<<4)&0x700)]
        dlt = [(-0.125 if (hb[0]&0x08) else 0.125), (-0.125 if (hb[0]&0x80) else 0.125),
               (-0.125 if (hb[1]&0x08) else 0.125), (-0.125 if (hb[1]&0x80) else 0.125)]
        for l in range(2): out[y:y+8] = dl1*(iq1s_grid[idx[l]]+dlt[l]); y += 8
        for l in range(2,4): out[y:y+8] = dl2*(iq1s_grid[idx[l]]+dlt[l]); y += 8
    return out
iq1s_tbl = np.frombuffer(open('D:/ninfer-hip-migrate/build/iq1s_grid.bin','rb').read(), dtype='<i1').reshape(2048,8).astype(np.float32)
iq1s_grid = iq1s_tbl.copy()

def grid_iq1s(idx): return iq1s_tbl[idx]

def deq_iq3xxs_block(b0):
    """98B: d + qs[64] + qh[8] + scales[6] (2+4byte) + (64 quantum)"""
    d = h2f(struct.unpack('<H', b0[0:2])[0]); out = np.zeros(256, np.float32)
    qs = b0[2:66]; qh = b0[66:74]; sc_h = b0[74:76]; sc_l = b0[76:80]
    for ib in range(8):
        b0b = np.frombuffer(sc_l, dtype='<u4')[0] + 0  # low 6 bits of the 4-byte word
        # official: db = d * (0.5f + (iq3xxs_grid_scale16h[ib] + low_bits)/2^...)
        # simplified from layer_bisect: use scale table
        db = d * (0.5 + float((sc_h[ib//4] >> 4*(ib%4)) & 0xF) + 0.0)
        base = 8*ib
        for l in range(4):
            signs = ksigns((sc_l[ib//2+0] >> ... ) if False else 0)
    return out
DEQF_IQ3XXS = None

# ---- use layer_bisect's proven deq functions by importing the module without running main ----
import importlib.util, sys
spec = importlib.util.spec_from_file_location('lb', 'D:/ninfer-hip-migrate/build/layer_bisect.py')
# layer_bisect executes top-level file I/O (opens ART, DUMP). Patch paths first is complex;
# instead re-implement the small helpers by copying from layer_bisect via exec of its defs only.