# 决定性：artifact vs 官方 GGUF 的 layer0 gdn/query 权重字节 + CPU 反量化对比
# artifact = .ninfer（引擎读这个），GGUF = lucebox 读的（输出正常）
import numpy as np, struct, os, json

os.chdir('D:/ninfer-hip-migrate/build')
exec(open('layer_bisect.py').read().split('if __name__')[0])

GG = r'D:\ninfer-hip-migrate\build\q38\Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp.gguf'

# 1) artifact 读取 layer0 gdn/query 权重
off, sh, fmt = obj_of('text/layers/0/gdn/query')
print('artifact:', fmt, sh, 'offset', off)
# 2) GGUF 读取同名 tensor
def parse_gguf(gpath):
    data = open(gpath, 'rb').read()
    pos = 0
    def r(n):
        nonlocal pos
        v = data[pos:pos+n]; pos += n; return v
    def u64():
        nonlocal pos
        v = struct.unpack('<Q', r(8))[0]; return v
    def u32():
        nonlocal pos
        v = struct.unpack('<I', r(4))[0]; return v
    def s():
        return r(u64()).decode('utf-8', 'replace')
    assert r(4) == b'GGUF'
    u32(); n_kv = u64(); n_t = u64()
    kv = {}
    for i in range(n_kv):
        k = s(); t = u32()
        if t == 8: kv[k] = s()
        elif t == 9:
            et = u32(); cnt = u64()
            kv[k] = [s() if et == 8 else None for _ in range(cnt)] if et == 8 else None
        elif t in (0,1): kv[k] = r(1)[0]
        elif t in (2,3): kv[k] = struct.unpack('<Hh'[t-2], r(2))[0]
        elif t in (4,5): kv[k] = struct.unpack('<Ii'[t-4], r(4))[0]
        elif t == 6: kv[k] = struct.unpack('<f', r(4))[0]
        elif t == 7: kv[k] = r(1)[0]
        elif t in (10,11): kv[k] = struct.unpack('<Qq'[t-10], r(8))[0]
        elif t == 12: kv[k] = struct.unpack('<d', r(8))[0]
        else: raise ValueError('type %d' % t)
    # tensor info
    tinfos = []
    for i in range(n_t):
        name = s()
        n_dims = u32()
        dims = [u64() for _ in range(n_dims)]
        typ = u32()
        # offset (v2+ has explicit offset as i64)
        toff = struct.unpack('<q', r(8))[0]
        tinfos.append((name, dims, typ, toff))
    return kv, tinfos, data

kv, tinfos, gdata = parse_gguf(GG)
print('gguf tensors:', len(tinfos))
for name, dims, typ, toff in tinfos:
    if '0.gate' in name or 'blk.0.attn_qkv' in name or 'blk.0.gdn.q' in name or 'layers.0.gdn.q' in name or 'layers.0.gdn.query' in name:
        print('  GGUF tensor:', name, dims, 'type', typ, 'off', toff)
# 打印前 20 个 tensor 名找 GDN query
for name, dims, typ, toff in tinfos[:30]:
    print(' ', name, dims, typ)