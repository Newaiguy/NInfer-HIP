# 验证 IQ1_M 反量化 + layer13 MLP gate/up/down CPU 对拍
# 输入 = 引擎 gdn[13] 输出, 对比 = 引擎 mlp[13] 输出; 重点是 gate 是 iq1m
import numpy as np, struct, os, sys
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

real = int(sys.argv[1]) if len(sys.argv) > 1 else 13
x = get_dec('gdn', real) if real % 4 != 3 else get_dec('attn', real)
eng_out = get_dec('mlp', real)
x = np.asarray(x, np.float32).reshape(1, -1)
print('layer %d: 输入=%s norm=%.4f 引擎 mlp norm=%.4f' % (real, 'gdn' if real%4!=3 else 'attn', np.linalg.norm(x), np.linalg.norm(eng_out)))
for w in ['gate', 'up', 'down']:
    off, sh, fmt = obj_of('text/layers/%d/mlp/%s' % (real, w))
    print('  %-5s shape=%s fmt=%s blocks=%d' % (w, sh, fmt, sh[1]//256))
# mlp_tail: x -> rmsnorm(post_attention_norm) -> h -> ffn(h)
in_off, _, _ = obj_of('text/layers/%d/post_attention_norm' % real)
inw = read_bf16_obj(in_off, 5120).astype(np.float64)
h = x.astype(np.float64) * (1.0 / np.sqrt(np.mean(x.astype(np.float64)**2, axis=1, keepdims=True) + 1e-6)) * (1.0 + inw)[None, :]
gW = deqmat('text/layers/%d/mlp/gate' % real, 17408)
uW = deqmat('text/layers/%d/mlp/up' % real, 17408)
gate = (h.astype(np.float32) @ gW.T).astype(np.float64)
up = (h.astype(np.float32) @ uW.T).astype(np.float64)
act = silu(gate) * up
dW = deqmat('text/layers/%d/mlp/down' % real, 5120)
down = (act.astype(np.float32) @ dW.T).astype(np.float64)
y = x.astype(np.float64) + down
c = cos(y, eng_out)
print('CPU mlp_out norm=%.4f  cos=%.8f  normratio=%.4f  %s' % (
    np.linalg.norm(y), c, np.linalg.norm(y)/np.linalg.norm(eng_out),
    'OK' if c > 0.999 else '**FAIL**'))