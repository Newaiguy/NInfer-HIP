# decode MLP (SwiGLU) CPU 对拍: layer0 MLP
# 输入 ffn_hin.bin (NINFER_FFN_ACT_PROBE dump, decode layer0 MLP 输入)
# 对比 ffn_act.bin (SwiGLU 激活输出) + 引擎 mlp[0] (layers_dec 记录, 或 gdn_x_after_0 下一段的输入?)
import numpy as np, os
os.chdir('D:/ninfer-hip-migrate/build')
exec(open('layer_bisect.py').read().split('if __name__')[0])
silu = lambda x: x / (1 + np.exp(-x))
def bf16_file(name, shp):
    u = np.frombuffer(open(name, 'rb').read(), dtype='<u2').astype('<u4')
    return (u << np.uint32(16)).view('<f4').reshape(*shp)
def cos(a, b):
    a = np.asarray(a, np.float64).ravel(); b = np.asarray(b, np.float64).ravel()
    return float(np.dot(a, b) / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-30))
def deqmat(bk, rows):
    off, sh, fmt = obj_of(bk); bpb = BB[fmt]; deqfn = DEQF[fmt]
    nblk = sh[1] // 256; rb = nblk * bpb
    M = np.zeros((rows, sh[1]), np.float32)
    for r in range(rows):
        base = HDR + off + r * rb
        M[r] = np.concatenate([deqfn(data[base + bb * bpb:base + (bb + 1) * bpb]) for bb in range(nblk)])
    return M

layer = 0
x = bf16_file('ffn_hin.bin', (1, 5120)).astype(np.float32)
eng_act = bf16_file('ffn_act.bin', (1, 17408)).astype(np.float32)
print('MLP layer0 decode: x norm=%.2f  eng_act norm=%.2f' % (np.linalg.norm(x), np.linalg.norm(eng_act)))

# SwiGLU: gate/up 权重
gW = deqmat('text/layers/%d/mlp/gate' % layer, 17408)   # [17408, 5120]
uW = deqmat('text/layers/%d/mlp/up' % layer, 17408)     # [17408, 5120]
gate = (x @ gW.T).astype(np.float64)
up = (x @ uW.T).astype(np.float64)
act = silu(gate) * up
print('gate norm=%.2f up norm=%.2f act norm=%.2f' % (np.linalg.norm(gate), np.linalg.norm(up), np.linalg.norm(act)))
c = cos(act, eng_act)
print('SwiGLU act vs 引擎 ffn_act: cos=%.8f' % c)
print('act[0,:6]  =', np.round(act[0, :6], 4))
print('eng_act[0,:6]=', np.round(eng_act[0, :6], 4))

# down 投影: MLP 输出 = x + down@act
dW = deqmat('text/layers/%d/mlp/down' % layer, 5120)   # [5120, 17408]
down = (act.astype(np.float32) @ dW.T).astype(np.float64)
y = x.astype(np.float64) + down
print('down norm=%.2f  mlp_out norm=%.2f' % (np.linalg.norm(down), np.linalg.norm(y)))
# 对比引擎 mlp[0] (layers_dec)
try:
    D = open('layers_dec.bin.bin', 'rb').read()
    import struct
    recs = {}
    pos = 0
    while pos + 72 <= len(D):
        h2 = struct.unpack('<18i', D[pos:pos + 72]); d, ll, tt = h2[15], h2[16], h2[17]
        tag = D[pos:pos + 15].split(b'\0')[0].decode('ascii', 'replace')
        recs.setdefault((tag, ll), []).append((d, tt, pos + 72)); pos += 72 + d * tt * 2
    if ('mlp', 0) in recs:
        eng_mlp = None
        for d, tt, p in recs[('mlp', 0)]:
            if tt == 1:
                u = np.frombuffer(D[p:p + d * 2], dtype='<u2').astype('<u4')
                eng_mlp = (u << np.uint32(16)).view('<f4')
        if eng_mlp is not None:
            c2 = cos(y, eng_mlp)
            print('MLP 输出 vs 引擎 mlp[0]: cos=%.8f normratio=%.4f' % (c2, np.linalg.norm(y) / np.linalg.norm(eng_mlp)))
    else:
        print('layers_dec 无 mlp[0] 记录')
except Exception as e:
    print('mlp[0] 对比跳过:', e)