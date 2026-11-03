import sys, struct, numpy as np, re
sys.path.insert(0, '.')
exec(open('layer_bisect.py').read().split('if __name__')[0])

# GPU grid from third_party
src = open(r'D:\ninfer-hip-migrate\ninfer\third_party\ggml-quants\src\ggml-common.h').read()
m = re.search(r'GGML_TABLE_BEGIN\(uint32_t, iq1s_grid_gpu, NGRID_IQ1S\)(.*?)GGML_TABLE_END', src, re.S)
grid_gpu = np.array([int(x, 16) for x in re.findall(r'0x[0-9a-fA-F]+', m.group(1))], dtype=np.uint32)

# CPU int8 grid from official table
iq1s = np.frombuffer(open('iq1s_grid.bin', 'rb').read(), dtype='<i1').reshape(2048, 8)
DELTA = 0.125

def deq_iq1m_cpu(b0):
    sc = np.frombuffer(b0[48:56], dtype='<u2')
    su = (sc[0] >> 12) | ((sc[1] >> 8) & 0xF0) | ((sc[2] >> 4) & 0xF00) | (sc[3] & 0xF000)
    d = h2f(su)
    out = np.zeros(256, np.float32)
    qs = b0[0:32]; qh = b0[32:48]; y = 0
    for ib in range(8):
        dl1 = d * (2 * ((sc[ib // 2] >> (6 * (ib % 2) + 0)) & 0x7) + 1)
        dl2 = d * (2 * ((sc[ib // 2] >> (6 * (ib % 2) + 3)) & 0x7) + 1)
        qb = qs[4 * ib:4 * ib + 4]; hb = qh[2 * ib:2 * ib + 2]
        idx = [qb[0] | ((hb[0] << 8) & 0x700), qb[1] | ((hb[0] << 4) & 0x700),
               qb[2] | ((hb[1] << 8) & 0x700), qb[3] | ((hb[1] << 4) & 0x700)]
        dlt = [DELTA if not (hb[0] & 0x08) else -DELTA, DELTA if not (hb[0] & 0x80) else -DELTA,
               DELTA if not (hb[1] & 0x08) else -DELTA, DELTA if not (hb[1] & 0x80) else -DELTA]
        for l in range(2): out[y:y + 8] = dl1 * (iq1s[idx[l]] + dlt[l]); y += 8
        for l in range(2, 4): out[y:y + 8] = dl2 * (iq1s[idx[l]] + dlt[l]); y += 8
    return out, d

# Official GPU per-32-group dot against q8_1 activation bytes
def dot_gpu(b0, act_i8, iqs):
    qs_b = b0[0:32]; qh_b = b0[32:48]
    sc = np.frombuffer(b0[48:56], dtype='<u2')
    su = (sc[0] >> 12) | ((sc[1] >> 8) & 0xF0) | ((sc[2] >> 4) & 0xF00) | (sc[3] & 0xF000)
    d = h2f(su)
    sumi = [0, 0]; sumf = [0.0, 0.0]
    a = act_i8.astype(np.int32)
    # 32 activations -> 8 groups of 4 (l0 in 0,2,4,6)
    for l0 in range(0, 8, 2):
        qhl = int(qh_b[2 * iqs + l0 // 4] >> (4 * ((l0 // 2) % 2)))
        qidx = int(qs_b[4 * iqs + l0 // 2]) | ((qhl & 0x07) << 8)
        grid = int(grid_gpu[qidx])
        grid0 = (grid >> 0) & 0x0F0F0F0F; grid1 = (grid >> 4) & 0x0F0F0F0F
        u0 = a[l0]; u1 = a[l0 + 1]
        g0b = np.array([(grid0 >> (8 * j)) & 0xFF for j in range(4)], dtype=np.int32)
        g1b = np.array([(grid1 >> (8 * j)) & 0xFF for j in range(4)], dtype=np.int32)
        u0b = np.array([(u0 >> (8 * j)) & 0xFF for j in range(4)], dtype=np.int32)
        u1b = np.array([(u1 >> (8 * j)) & 0xFF for j in range(4)], dtype=np.int32)
        sumi[l0 // 4] += int(np.dot(g0b, u0b)) + int(np.dot(g1b, u1b))
        delta = -1.0 + 0.125 - (qhl & 0x08) * (2 * 0.125 / 8)
        sumy = int(u0b.sum()) + int(u1b.sum())
        sumf[l0 // 4] += delta * sumy
    tmp = int(sc[iqs // 2] >> (6 * (iqs % 2)))
    sc0 = 2 * ((tmp >> 0) & 7) + 1; sc1 = 2 * ((tmp >> 3) & 7) + 1
    return d * ((sumi[0] + sumf[0]) * sc0 + (sumi[1] + sumf[1]) * sc1)

# Test on layer13 gate first block, first 32 activation bytes (random-ish from x13)
# Read one block from artifact
g_off, _, gfmt = obj_of('text/layers/13/mlp/gate')
b0 = data[HDR + g_off:HDR + g_off + 56]
# activations: use token0 of layer13 input (need x13). Use simple ramp as stand-in, compare formulas:
act = np.arange(32, dtype=np.int32) % 16 - 8
# CPU: value = sum over 256 of deq*w; for just this 32-group: deq_iq1m_cpu block slice [32*iqs:32*(iqs+1)]
ref_all, d = deq_iq1m_cpu(b0)
cpu_g0 = ref_all[0:32]
# q8_1: code = round(act/scale_of_32), but here act is already integers; emulate dp4a on q8 codes
# GPU dot uses q8 codes (int8) - here act is code
gpu_g0 = dot_gpu(b0, act, 0)
cpu_dot = float(np.dot(cpu_g0, act))
print(f'group0: cpu_iq1m_deq·act={cpu_dot:.4f}  gpu_dot={gpu_g0:.4f}')
print('ratio', gpu_g0/cpu_dot if cpu_dot else 0)