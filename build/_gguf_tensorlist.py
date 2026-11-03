# 简单 GGUF 解析：只读 tensor 列表（name, dims, type, offset），不解析 KV 值
import struct
GG = r'D:\ninfer-hip-migrate\build\q38\Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp.gguf'
data = open(GG, 'rb').read()
pos = 0
def r(n):
    global pos
    v = data[pos:pos+n]; pos += n; return v
def u64():
    global pos; v = struct.unpack('<Q', r(8))[0]; return v
def u32():
    global pos; v = struct.unpack('<I', r(4))[0]; return v
def s():
    return r(u64()).decode('utf-8', 'replace')
assert r(4) == b'GGUF'
ver = u32(); n_kv = u64(); n_t = u64()
print('ver', ver, 'n_kv', n_kv, 'n_t', n_t)

def skip_val(t):
    global pos
    if t == 8: s()
    elif t == 9:
        et = u32(); cnt = u64()
        for _ in range(cnt):
            if et == 8: s()
            elif et == 5: r(4)
            elif et == 4: r(4)
            elif et == 6: r(4)
            elif et == 0: r(1)
            elif et == 1: r(1)
            elif et == 2: r(2)
            elif et == 3: r(2)
            elif et == 7: r(1)
            elif et == 10: r(8)
            elif et == 11: r(8)
            elif et == 12: r(8)
            elif et == 9: raise ValueError('nested array')
            else: raise ValueError('arr elem type %d' % et)
    elif t in (0,1,7): r(1)
    elif t in (2,3): r(2)
    elif t in (4,5,6): r(4)
    elif t in (10,11,12): r(8)
    else: raise ValueError('type %d' % t)

for i in range(n_kv):
    k = s(); t = u32()
    if 'token' not in k and 'vocab' not in k:
        skip_val(t)
    else:
        # arrays of strings (big); skip via type
        if t == 9:
            et = u32(); cnt = u64()
            if et == 8:
                for _ in range(cnt): s()
            else:
                raise ValueError('token arr elem not string: %d' % et)
        else:
            skip_val(t)

# tensor info
tinfos = []
for i in range(n_t):
    name = s()
    n_dims = u32()
    dims = [u64() for _ in range(n_dims)]
    typ = u32()
    toff = struct.unpack('<q', r(8))[0]
    tinfos.append((name, dims, typ, toff))
print('tensors:', len(tinfos))
for name, dims, typ, toff in tinfos[:40]:
    print(' ', name, dims, 'typ', typ, 'off', toff)