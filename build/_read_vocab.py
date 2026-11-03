# -*- coding: utf-8 -*-
# 读取 GGUF tokenizer（GGUF v3 类型枚举），查 token 98330/10290/117 文本
import struct
GG = r'D:\ninfer-hip-migrate\build\q38\Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp.gguf'
data = open(GG, 'rb').read()
pos = 0
def r(n):
    global pos
    v = data[pos:pos+n]; pos += n; return v
def u32():
    global pos
    v = struct.unpack('<I', r(4))[0]; return v
def u64():
    global pos
    v = struct.unpack('<Q', r(8))[0]; return v
def s():
    return r(u64()).decode('utf-8', 'replace')
assert r(4) == b'GGUF'
u32()
nt = u64()

def rd_val(t):
    if t == 0: return r(1)
    if t == 1: return r(1)
    if t == 2: return struct.unpack('<H', r(2))[0]
    if t == 3: return struct.unpack('<h', r(2))[0]
    if t == 4: return u32()
    if t == 5: return struct.unpack('<i', r(4))[0]
    if t == 6: return struct.unpack('<f', r(4))[0]
    if t == 7: return r(1)  # bool
    if t == 8: return s()    # STRING
    if t == 9:               # ARRAY
        et = u32(); cnt = u64()
        return [rd_val(et) for _ in range(cnt)]
    if t == 10: return u64()
    if t == 11: return struct.unpack('<q', r(8))[0]
    if t == 12: return struct.unpack('<d', r(8))[0]
    raise ValueError('type ' + str(t))

kv = {}
for i in range(nt):
    k = s()
    t = u32()
    kv[k] = rd_val(t)

toks = kv.get('tokenizer.ggml.tokens', None)
print('vocab size:', len(toks) if toks else None)
if toks:
    for t in [98330, 10290, 117, 40985, 10303, 29507, 11345, 96866, 35413, 96058, 9419, 760, 248046, 248044]:
        print(t, repr(toks[t]) if t < len(toks) else 'OOB')