# Q4_K 反量化 (照 ggml_bridge Decoder<Q4_K>) 对拍 output_head matmul.
# Q4_K block: 256 元素 / 144 字节; d,m half; scale_min_k4; nibble 值 0..15.
# dot = d*sc*(dot4(q, a)) - d*m*(sum a), 其中 q ∈ [0,15] (无符号)
import struct, numpy as np
HDR=249856; ART=r'E:\ninfer-models\qwen3_8_27b_gsq_iq3s.ninfer'
data=open(ART,'rb').read()
def h2f(u): return struct.unpack('<e',struct.pack('<H',u))[0]
def scale_min_k4(b12, j):
    # b12: 12 bytes scales at offset 4..16 (K_SCALE_SIZE=12)
    if j < 4:
        sc = b12[j] & 63; m = b12[j+4] & 63
    else:
        sc = (b12[j+4] & 0xF) | ((b12[j-4] >> 6) << 4)
        m  = (b12[j+4] >> 4) | ((b12[j] >> 6) << 4)
    return sc, m
def deq_q4k_block(b0):
    # b0: 144 bytes -> 256 values fp32 = d*sc*(q) - d*m, q in [0,15]
    d = h2f(struct.unpack('<H',b0[0:2])[0]); m_ = h2f(struct.unpack('<H',b0[2:4])[0])
    out = np.zeros(256, np.float32)
    for u in range(8):
        sc, m = scale_min_k4(b0[4:16], u)  # scales at offset 4..11
        fs = d * float(sc); fm = d * float(m_)
        qs = b0[16+32*(u//2) : 16+32*(u//2)+32]
        # u0: low nibbles, u1: high nibbles
        shift = 4*(u&1)
        vals = np.zeros(32, np.float32)
        for i in range(32):
            qv = (qs[i//4] >> (4*(i%4))) & 0xF if False else 0
        # 重新: qs 是 32 字节, 每字节 2 nibble, 32 值
        for i in range(32):
            by = qs[i//2]
            nv = (by >> (4*(i&1))) & 0xF
            vals[i] = float(nv)  # 未 scale
        out[u*32:(u+1)*32] = vals * fs - fm
    return out
# 简化正确版: 直接按 llama 布局, u 半块索引每 16 值一组, Q4_K 半子块 32 值由 qs[16*u/2...] 的低/高 nibble
def deq_q4k_correct(b0):
    d = h2f(struct.unpack('<H',b0[0:2])[0]); mm = h2f(struct.unpack('<H',b0[2:4])[0])
    out = np.zeros(256, np.float32)
    for u in range(8):
        sc, m = scale_min_k4(b0[4:16], u)
        fs = d*float(sc); fm = d*float(mm)*float(m)
        base = 16+32*(u//2); shift = 4*(u&1)
        vals = np.zeros(32, np.float32)
        for i in range(32):
            by = b0[base+i]
            nv = (by >> (4*(i&1) + shift)) & 0xF
            vals[i] = float(nv)*fs - fm
        out[u*32:(u+1)*32] = vals
    return out
# 验证 block 布局: 采样 output_head row0 第一 block, 看量级
import json
path=ART
with open(path,'rb') as f:
    hd=f.read(32); jb=struct.unpack('<Q',hd[8:16])[0]; f.seek(32); hdr=json.loads(f.read(jb))
b=hdr['bindings']; objmap={o['id']:o for o in hdr['objects']}
oid=b['text/output_head']['object']; obj=objmap[oid]
print('output_head obj:', obj['shape'], obj['format'], obj['bytes'], obj['offset'])
off=obj['offset']
# Q4_K 行字节 = 5120/256 * 144 = 2880
rowbytes=20*144
row0 = data[HDR+off:HDR+off+rowbytes]
vals = deq_q4k_correct(row0[:144])
print('Q4_K row0 blk0 absmax=%.4f first8=%s' % (np.abs(vals).max(), np.round(vals[:8],4)))
# final_hidden (rmsnorm 后 prefill 末 token)
uh=np.frombuffer(open('layers_dump_final_hidden.bin','rb').read(),dtype='<u2').astype('<u4')
hidden=(uh<<np.uint32(16)).view('<f4')
print('hidden absmax=%.4f' % np.abs(hidden).max())
# CPU 算 output_head 前 64 行 logits
def matmul_rows(row0, nrows):
    out=np.zeros(nrows,np.float32)
    for r in range(nrows):
        rowoff=off+r*rowbytes; acc=0.0
        for bb in range(20):
            b0=data[HDR+rowoff+bb*144:HDR+rowoff+(bb+1)*144]
            v=deq_q4k_correct(b0)
            acc+=np.dot(v,hidden[bb*256:(bb+1)*256])
        out[r]=acc
    return out
cpu_logits=matmul_rows(0,64)
print('cpu logits[0:8]=', np.round(cpu_logits[:8],3))
# 引擎 logits 对应值 (layers_dump_prefill_logits.bin)
lg=np.frombuffer(open('layers_dump_prefill_logits.bin','rb').read(),dtype='<u2')
print('引擎 logits 文件元素:', len(lg))
lgv=(lg.astype('<u4')<<np.uint32(16)).view('<f4')
print('引擎 logits[0:8]=', np.round(lgv[:8],3))
print('引擎 logits max idx:', int(lgv.argmax()), 'val', round(float(lgv.max()),3))
def cos(a,b):
    a=a.ravel().astype(np.float64);b=b.ravel().astype(np.float64)
    return float(np.dot(a,b)/max(np.sqrt(np.dot(a,a))*np.sqrt(np.dot(b,b)),1e-30))
print('cos(cpu, eng)[:64]=%.6f' % cos(cpu_logits, lgv[:64]))