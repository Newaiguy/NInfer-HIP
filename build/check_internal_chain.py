# 引擎内部层间传递自洽验证（新 exe dump layer_l13.bin）
# 每层 mixer 输入(gdn-in/attn-in) 应 == 上一层 mlp 输出
import numpy as np, struct, os
os.chdir('D:/ninfer-hip-migrate/build')
D = open('layers_fix.bin', 'rb').read()
def build_recs():
    pos = 0; recs = {}
    while pos + 72 <= len(D):
        h2 = struct.unpack('<18i', D[pos:pos+72]); d, ll, tt = h2[15], h2[16], h2[17]
        t = D[pos:pos+15].split(b'\0')[0].decode('ascii', 'replace')
        recs.setdefault((t, ll), []).append((d, tt, pos+72))
        pos += 72 + d*tt*2
    return recs
RECS = build_recs()
def get0(tag, l):
    d, tt, p = RECS[(tag, l)][0]
    u = np.frombuffer(D[p:p+d*tt*2], dtype='<u2').astype('<u4')
    return (u << np.uint32(16)).view('<f4').reshape(tt, d)
def cos(a, b):
    a = np.asarray(a, np.float64).ravel(); b = np.asarray(b, np.float64).ravel()
    return float(np.dot(a, b)/max(np.linalg.norm(a)*np.linalg.norm(b), 1e-30))

attn = {3,7,11,15,19,23,27,31,35,39,43,47,51,55,59,63}
print('=== engine internal layer-passing (112 tokens) ===')
worst = 1.0
prev = get0('embed', -1)[0]   # [T=112, 5120]
gidx = fidx = 0
for layer in range(64):
    if layer in attn:
        inp = get0('attn-in', fidx)[0]
        c = cos(prev, inp)
        if c < worst: worst = c
        prev = get0('mlp', layer)[0]
        fidx += 1
    else:
        inp = get0('gdn-in', gidx)[0]
        c = cos(prev, inp)
        if c < worst: worst = c
        prev = get0('mlp', layer)[0]
        gidx += 1
    if c < 0.999:
        print(f'  layer {layer}: prev vs input cos={c:.6f} <== BREAK')
print('overall worst layer-passing cos:', worst)