# CPU final: final_pre(engine dump) -> rmsnorm(final_norm) -> lm_head(Q4_K) -> logits vs 引擎 prefill_logits
import struct, numpy as np, json

ART = r'E:\ninfer-models\qwen3_8_27b_gsq_iq3s.ninfer'
HDR = 249856
data = open(ART, 'rb').read()
with open(ART, 'rb') as f:
    hd = f.read(32); jb = struct.unpack('<Q', hd[8:16])[0]; f.seek(32)
    hdr = json.loads(f.read(jb))
objmap = {o['id']: o for o in hdr['objects']}
def obj_of(bk):
    v = hdr['bindings'][bk]
    o = objmap[v['object']]
    return o['offset'], o['shape'], o['format']

def h2f(u): return struct.unpack('<e', struct.pack('<H', u))[0]
def deq_q4k_block(b0):
    d = h2f(struct.unpack('<H', b0[0:2])[0]); dmin = h2f(struct.unpack('<H', b0[2:4])[0])
    scales = b0[4:16]; q = b0[16:144]
    out = np.zeros(256, np.float32)
    def gsm(j):
        if j < 4:
            return scales[j] & 63, scales[j+4] & 63
        return (scales[j+4] & 0xF) | ((scales[j-4] >> 6) << 4), (scales[j+4] >> 4) | ((scales[j] >> 6) << 4)
    for j in range(0, 256, 64):
        sc0, m0 = gsm((j//64)*2 + 0); sc1, m1 = gsm((j//64)*2 + 1)
        d1 = d * sc0; m1v = dmin * m0; d2 = d * sc1; m2v = dmin * m1
        for l in range(32):
            out[j+l] = d1 * (q[(j//64)*32+l] & 0xF) - m1v
            out[j+32+l] = d2 * (q[(j//64)*32+l] >> 4) - m2v
    return out

def cos(a, b):
    a = np.asarray(a, np.float64).ravel(); b = np.asarray(b, np.float64).ravel()
    return float(np.dot(a, b)/max(np.sqrt(np.dot(a, a))*np.sqrt(np.dot(b, b)), 1e-30))

def load_bf(name, n):
    u = np.fromfile(name, dtype='<u2')
    return (u.astype('<u4') << np.uint32(16)).view('<f4')[:n]

# final-pre (layer 98 in dump = final_norm input? 看 text.cpp: debug_layer_checksum('final-pre', 98, xf) 在 rmsnorm 之后!
# 所以 final-pre dump 就是 final_norm 输出 xf!
xf_eng = load_bf('layers_fix_final_hidden.bin', 5120)  # last_xf = xf slice(1) = final_norm 后 hidden
print('final_hidden range', xf_eng.min(), xf_eng.max())

# CPU: 从 final-pre(即 final_norm 输出 xf) 直接 lm_head
# 但为了独立验证, 也从 mlp63 (final_norm 输入) 重算
D = open('layers_fix.bin','rb').read()
def get_dump(tag, l):
    pos = 0
    while pos+72 <= len(D):
        h2 = struct.unpack('<18i', D[pos:pos+72]); d, ll, tt = h2[15], h2[16], h2[17]
        t2 = D[pos:pos+15].split(b'\0')[0].decode('ascii','replace')
        if t2 == tag and ll == l:
            u = np.frombuffer(D[pos+72:pos+72+d*tt*2], dtype='<u2').astype('<u4')
            return (u << np.uint32(16)).view('<f4').reshape(tt, d).squeeze(0)
        pos += 72 + d*tt*2
    raise KeyError((tag, l))
x_mlp63 = get_dump('mlp', 63).astype(np.float64)   # final_norm 输入
fn_off, fn_sh, _ = obj_of('text/final_norm')
fnw = np.frombuffer(data[HDR+fn_off:HDR+fn_off+5120*2], dtype='<u2').astype('<u4')
fnw = (fnw << np.uint32(16)).view('<f4')
inv = 1.0/np.sqrt(np.mean(x_mlp63**2) + 1e-6)
xf_cpu = (x_mlp63 * inv * (fnw + 1.0)).astype(np.float32)
print('CPU xf vs 引擎 final_hidden cos:', cos(xf_cpu, xf_eng))

# lm_head: output_head Q4_K [248320, 5120]
oh_off, oh_sh, _ = obj_of('text/output_head')
print('output_head shape', oh_sh, 'off', oh_off)
nrows, ncols = oh_sh[0], oh_sh[1]
blockbytes = 144; nblk = ncols // 256
rowbytes = nblk * blockbytes
# 只算部分行 (前 2000 + argmax 附近) 验证数值, 全量太慢
idxs = list(range(0, 2000)) + [148636, 148637, 148635, 32875, 82159]
idxs = sorted(set(idxs))
logits_cpu = np.zeros(nrows, np.float32)
for r in idxs:
    rowoff = oh_off + r * rowbytes
    acc = 0.0
    for bb in range(nblk):
        b0 = data[HDR+rowoff+bb*blockbytes : HDR+rowoff+(bb+1)*blockbytes]
        acc += float(np.dot(deq_q4k_block(b0), xf_cpu[bb*256:(bb+1)*256]))
    logits_cpu[r] = acc
logits_eng = load_bf('layers_fix_prefill_logits.bin', 248320)
# 对比样本行
cs = cos(logits_cpu[idxs], logits_eng[idxs])
print('cos(CPU logits sample, eng logits sample) =', cs)
for r in idxs[:10]:
    print(r, 'CPU', round(float(logits_cpu[r]),3), 'ENG', round(float(logits_eng[r]),3))
print('argmax148636 CPU:', round(float(logits_cpu[148636]),3), 'ENG:', round(float(logits_eng[148636]),3))
