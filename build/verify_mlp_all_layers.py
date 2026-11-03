# MLP (SwiGLU) 全 64 层 CPU 对拍 (decode step1, layers_dec.bin.bin)
# 输入 = 引擎 gdn[real]/attn[real] 输出; 先 rmsnorm(post_attention_norm) 再 ffn
# 对比 = 引擎 mlp[real] 输出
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

only = sys.argv[1:]
rng = [int(L) for L in only] if only else range(64)
print('MLP 全层对拍 (decode step1, 含 post_attention_norm rmsnorm):')
print('real  tag     x_norm   cpu_out  eng_out  normratio  cos')
fail = 0; missing = 0
for real in rng:
    x = get_dec('gdn', real) if real % 4 != 3 else get_dec('attn', real)
    if x is None:
        print('%2d  missing input' % real); missing += 1; continue
    eng_out = get_dec('mlp', real)
    if eng_out is None:
        print('%2d  missing mlp' % real); missing += 1; continue
    x = np.asarray(x, np.float32).reshape(1, -1)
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
    c = cos(y, np.asarray(eng_out, np.float64))
    nr = np.linalg.norm(y) / np.linalg.norm(np.asarray(eng_out, np.float64))
    ok = c > 0.999
    if not ok: fail += 1
    print('%2d  %-4s  %8.2f  %9.2f  %9.2f  %7.4f  %.8f %s' % (
        real, 'attn' if real % 4 == 3 else 'gdn', np.linalg.norm(x),
        np.linalg.norm(y), np.linalg.norm(np.asarray(eng_out, np.float64)), nr, c,
        'OK' if ok else '**FAIL**'))
print()
print('MLP 全层: %s' % ('全部通过 ✅' if fail == 0 else '%d 层失败 ❌' % fail))
if missing: print('缺失记录 %d 层' % missing)