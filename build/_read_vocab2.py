# -*- coding: utf-8 -*-
import struct
GG = r'D:\ninfer-hip-migrate\build\q38\Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp.gguf'
data = open(GG, 'rb').read()
pos = 0
def r(n):
    global pos
    v = data[pos:pos+n]; pos += n; return v
def u32():
    global pos; v = struct.unpack('<I', r(4))[0]; return v
def u64():
    global pos; v = struct.unpack('<Q', r(8))[0]; return v
def s():
    return r(u64()).decode('utf-8', 'replace')
magic = r(4); ver = u32(); n_kv = u64(); n_tensors = u64()

def rd_val(t, depth=0):
    global pos
    if t == 0: return r(1)
    if t == 1: return r(1)
    if t == 2: return struct.unpack('<H', r(2))[0]
    if t == 3: return struct.unpack('<h', r(2))[0]
    if t == 4: return u32()
    if t == 5: return struct.unpack('<i', r(4))[0]
    if t == 6: return struct.unpack('<f', r(4))[0]
    if t == 7: return r(1)
    if t == 8: return s()
    if t == 9:
        et = u32(); cnt = u64()
        return [rd_val(et, depth+1) for _ in range(cnt)]
    if t == 10: return u64()
    if t == 11: return struct.unpack('<q', r(8))[0]
    if t == 12: return struct.unpack('<d', r(8))[0]
    raise ValueError(f'depth{depth} type {t} at pos {pos}')

kv = {}
for i in range(n_kv):
    k = s()
    t = u32()
    try:
        kv[k] = rd_val(t)
    except ValueError as e:
        print(f'FAIL at kv {i} key={k[:60]!r}: {e}')
        break
else:
    print('all kv parsed:', len(kv))
toks = kv.get('tokenizer.ggml.tokens', None)
if toks:
    print('vocab size:', len(toks))
    for t in [98330, 10290, 117, 760, 9419, 248046, 248044, 13, 561]:
        print(t, repr(toks[t]))
else:
    print('no tokens key; have:', [k for k in kv.keys()][:10])