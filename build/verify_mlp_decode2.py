# 修正版: decode MLP (SwiGLU) CPU 对拍 layer0
# 输入 = 引擎 gdn[0] tt=1 (decode 的 GDN 输出 = MLP 输入)
# 对比 = 引擎 mlp[0] tt=1 (decode 的 MLP 输出)
import numpy as np, struct, os
os.chdir('D:/ninfer-hip-migrate/build')
exec(open('layer_bisect.py').read().split('if __name__')[0])
silu = lambda x: x / (1 + np.exp(-x))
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

D = open('layers_dec.bin.bin', 'rb').read()
recs = {}; pos = 0
while pos + 72 <= len(D):
    h2 = struct.unpack('<18i', D[pos:pos + 72]); d, ll, tt = h2[15], h2[16], h2[17]
    tag = D[pos:pos + 15].split(b'\0')[0].decode('ascii', 'replace')
    recs.setdefault((tag, ll), []).append((d, tt, pos + 72)); pos += 72 + d * tt * 2
def get_dec(tag, ll):
    for d, tt, p in recs.get((tag, ll), []):
        if tt == 1:
            u = np.frombuffer(D[p:p + d * tt * 2], dtype='<u2').astype('<u4')
            return (u << np.uint32(16)).view('<f4')
    return None

layer = 0
x = get_dec('gdn', layer).astype(np.float32)     # decode MLP 输入 (GDN 输出)
eng_out = get_dec('mlp', layer)                   # decode MLP 输出
print('decode real%d MLP: x norm=%.4f  eng_mlp_out norm=%.4f' % (layer, np.linalg.norm(x), np.linalg.norm(eng_out)))
gW = deqmat('text/layers/%d/mlp/gate' % layer, 17408)
uW = deqmat('text/layers/%d/mlp/up' % layer, 17408)
gate = (x @ gW.T).astype(np.float64)
up = (x @ uW.T).astype(np.float64)
act = silu(gate) * up
dW = deqmat('text/layers/%d/mlp/down' % layer, 5120)
down = (act.astype(np.float32) @ dW.T).astype(np.float64)
y = x.astype(np.float64) + down
print('CPU: gate=%.2f up=%.2f act=%.2f down=%.2f mlp_out=%.4f' % (np.linalg.norm(gate), np.linalg.norm(up), np.linalg.norm(act), np.linalg.norm(down), np.linalg.norm(y)))
print('CPU vs 引擎 decode mlp[0]: cos=%.8f normratio(cpu/eng)=%.4f' % (cos(y, eng_out), np.linalg.norm(y) / np.linalg.norm(eng_out)))
print('y[:6]  =', np.round(y[:6], 6))
print('eng[:6]=', np.round(eng_out[:6], 6))