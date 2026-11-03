# 决定性实验：prefill raw 投影对比
# gdn_qkv.bin = engine prefill conv 前 raw qkv [10240, T] (最后一次 visit)
# layer_all6.bin gdn-in = prefill 输入 h (多 visit, 每 4 次)
# 用最后一次 visit 的 gdn-in 复算投影, 对比 engine raw
import numpy as np, struct
exec(open('gdn_chain_isolate.py').read().split('# 1) input_norm')[0])

# 读 gdn_qkv.bin (bf16, [10240, 133])
qkv_all = bf('gdn_qkv.bin').reshape(10240, 133)
print('gdn_qkv.bin shape:', qkv_all.shape)

# layer_all6 的 gdn-in 记录
D = open('layer_all6.bin','rb').read()
def get_all(tag, l):
    pos = 0; out = []
    while pos+72 <= len(D):
        h2 = struct.unpack('<18i', D[pos:pos+72]); d, ll, tt = h2[15], h2[16], h2[17]
        t2 = D[pos:pos+15].split(b'\0')[0].decode('ascii','replace')
        if t2 == tag and ll == l:
            u = np.frombuffer(D[pos+72:pos+72+d*tt*2], dtype='<u2').astype('<u4')
            out.append((u << np.uint32(16)).view('<f4').reshape(tt, d))
        pos += 72 + d*tt*2
    return out
visits = get_all('gdn-in', 0)
print('gdn-in layer0 visits:', len(visits), [v.shape for v in visits])

layer = 0; k = 5120
in_off, in_sh, _ = obj_of(f'text/layers/{layer}/input_norm')
inw = read_bf16_obj(in_off, k)

def proj(bk, rows, h):
    off, sh, fmt = obj_of(bk)
    return matmul_quant(off, rows, k, fmt, h)

# 对每个 visit 的最后一个 token 复算投影, 对比 gdn_qkv.bin 对应列
for vi, x in enumerate(visits):
    T = x.shape[0]
    x_last = x[T-1].astype(np.float32)
    inv = 1.0/np.sqrt(np.mean(x_last.astype(np.float64)**2) + 1e-6)
    h = (x_last * float(inv) * (inw + 1.0)).astype(np.float32)
    q=proj(f'text/layers/{layer}/gdn/query',2048,h); kk=proj(f'text/layers/{layer}/gdn/key',2048,h); v=proj(f'text/layers/{layer}/gdn/value',6144,h)
    qkv_cpu = np.concatenate([q,kk,v])
    # 找 gdn_qkv.bin 的哪一列匹配 (prefill 最后一次 visit)
    for col in range(qkv_all.shape[1]):
        c = cos(qkv_cpu, qkv_all[:,col])
        if c > 0.999:
            print(f'visit {vi} (T={T}) last-token CPU vs gdn_qkv col {col}: cos={c:.6f}')
            break
    else:
        best = max(cos(qkv_cpu, qkv_all[:,c2]) for c2 in range(qkv_all.shape[1]))
        print(f'visit {vi} (T={T}) last-token: NO column matches, best cos={best:.6f}')

# 详细对比最后一个 visit 的最后一个 token: 分 q/k/v/z 段
vi = len(visits)-1
x = visits[vi]; T = x.shape[0]
x_last = x[T-1].astype(np.float32)
inv = 1.0/np.sqrt(np.mean(x_last.astype(np.float64)**2) + 1e-6)
h = (x_last * float(inv) * (inw + 1.0)).astype(np.float32)
q=proj(f'text/layers/{layer}/gdn/query',2048,h); kk=proj(f'text/layers/{layer}/gdn/key',2048,h); v=proj(f'text/layers/{layer}/gdn/value',6144,h); z=proj(f'text/layers/{layer}/gdn/z',6144,h)
qkv_cpu = np.concatenate([q,kk,v])
col = int(np.argmax([cos(qkv_cpu, qkv_all[:,c2]) for c2 in range(qkv_all.shape[1])]))
print(f'\nbest column {col}:')
print('  q cos=%.5f  k cos=%.5f  v cos=%.5f' % (cos(q,qkv_all[0:2048,col]), cos(kk,qkv_all[2048:4096,col]), cos(v,qkv_all[4096:10240,col])))
print('  norm cpu q/k/v: %.2f %.2f %.2f | eng: %.2f %.2f %.2f' % (np.linalg.norm(q),np.linalg.norm(kk),np.linalg.norm(v),np.linalg.norm(qkv_all[0:2048,col]),np.linalg.norm(qkv_all[2048:4096,col]),np.linalg.norm(qkv_all[4096:10240,col])))