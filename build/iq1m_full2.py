import sys, struct, numpy as np, re
sys.path.insert(0, '.')
exec(open('layer_bisect.py').read().split('if __name__')[0])

src = open(r'D:\ninfer-hip-migrate\ninfer\third_party\ggml-quants\src\ggml-common.h').read()
m = re.search(r'GGML_TABLE_BEGIN\(uint32_t, iq1s_grid_gpu, NGRID_IQ1S\)(.*?)GGML_TABLE_END', src, re.S)
grid_gpu = np.array([int(x, 16) for x in re.findall(r'0x[0-9a-fA-F]+', m.group(1))], dtype=np.uint32)

def quantize_q8_1(x):
    n = len(x); out = np.zeros(n, dtype=np.int32); sc = np.zeros(n // 32)
    for b in range(n // 32):
        blk = x[b * 32:(b + 1) * 32]
        d = max(np.max(np.abs(blk)), 1e-9) / 127.0
        sc[b] = d
        out[b * 32:(b + 1) * 32] = np.clip(np.round(blk / d), -127, 127).astype(np.int32)
    return out, sc

def dot_gpu_full(b0, act_codes, act_scale, iqs):
    qs_b = b0[0:32]; qh_b = b0[32:48]
    sc = np.frombuffer(b0[48:56], dtype='<u2')
    su = (sc[0] >> 12) | ((sc[1] >> 8) & 0xF0) | ((sc[2] >> 4) & 0xF00) | (sc[3] & 0xF000)
    d = h2f(su)
    a = act_codes.astype(np.int32)
    sumi = [0, 0]; sumf = [0.0, 0.0]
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
    return d * act_scale * ((sumi[0] + sumf[0]) * sc0 + (sumi[1] + sumf[1]) * sc1)

D = open('layers_fix.bin', 'rb').read()
def recs(tag):
    pos = 0; out = {}
    while pos + 72 <= len(D):
        h2 = struct.unpack('<18i', D[pos:pos + 72]); d, ll, tt = h2[15], h2[16], h2[17]
        t = D[pos:pos + 15].split(b'\0')[0].decode('ascii', 'replace')
        if t == tag:
            u = np.frombuffer(D[pos + 72:pos + 72 + d * tt * 2], dtype='<u2').astype('<u4')
            out[ll] = (u << np.uint32(16)).view('<f4')
        pos += 72 + d * tt * 2
    return out

mlp = recs('mlp'); gdn = recs('gdn')
x = mlp[12].reshape(16, 5120)[0].astype(np.float32)
x13 = x + gdn_forward_cpu(x, 13)
print('|x13|', np.linalg.norm(x13))

g_off, _, gfmt = obj_of('text/layers/13/mlp/gate')
q8, qsc = quantize_q8_1(x13)
bpb = 56; nblk = 5120 // 256; rb = nblk * bpb
NROW = 64
gate = np.zeros(NROW)
for r in range(NROW):
    rowoff = g_off + r * rb; acc = 0.0
    for bb in range(20):
        b0 = data[HDR + rowoff + bb * bpb:HDR + rowoff + (bb + 1) * bpb]
        for iqs in range(8):
            codes = q8[bb * 256 + iqs * 32:bb * 256 + (iqs + 1) * 32]
            acc += dot_gpu_full(b0, codes, qsc[bb * 8 + iqs], iqs)
    gate[r] = acc
print('GPU-dot gate first64 |', np.linalg.norm(gate), 'sample0', gate[0])
# full 17408 rows too slow; compare with engine via mlp13: need gate*up*dn. do up/down with matmul_quant
u_off, _, ufmt = obj_of('text/layers/13/mlp/up')
d_off, _, dfmt = obj_of('text/layers/13/mlp/down')
up = matmul_quant(u_off, 17408, 5120, ufmt, x13)
print('up |', np.linalg.norm(up))
# gate full 17408 (slow ~2min) - do it
print('computing full gate...')
gate_full = np.zeros(17408)
for r in range(17408):
    rowoff = g_off + r * rb; acc = 0.0
    for bb in range(20):
        b0 = data[HDR + rowoff + bb * bpb:HDR + rowoff + (bb + 1) * bpb]
        for iqs in range(8):
            codes = q8[bb * 256 + iqs * 32:bb * 256 + (iqs + 1) * 32]
            acc += dot_gpu_full(b0, codes, qsc[bb * 8 + iqs], iqs)
    gate_full[r] = acc
act = silu(gate_full) * up
down = matmul_quant(d_off, 5120, 17408, dfmt, act)
out = x13 + down
m13_eng = mlp[13].reshape(16, 5120)[0]
print(f'layer13 ffn (official GPU dot): cos={cos(out, m13_eng):.6f} |cpu|={np.linalg.norm(out):.2f} |eng|={np.linalg.norm(m13_eng):.2f}')