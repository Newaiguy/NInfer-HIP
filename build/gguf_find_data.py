# 从 GGUF 读官方 output.weight 前 N 行，反量化后与 ninfer artifact 的 output_head 对比
# 目的: 判别 paris 乱码是 final hidden 错 还是 artifact output_head 转换错
import numpy as np, struct, sys, os, time

GG = r'D:\ninfer-hip-migrate\build\q38\Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp.gguf'
f = open(GG, 'rb')
f.seek(0, 2)
fsize = f.tell()
f.seek(0)

def r(n):
    return f.read(n)
def u64():
    return struct.unpack('<Q', r(8))[0]
def u32():
    return struct.unpack('<I', r(4))[0]
def rs():
    return r(u64()).decode('utf-8', 'replace')

assert r(4) == b'GGUF'
ver = u32(); n_kv = u64(); n_t = u64()
print('GGUF v%d kv=%d tensors=%d size=%.1fGB' % (ver, n_kv, n_t, fsize/1e9))

# 流式跳过 KV，不存储大数组
ELEM_SZ = {0:1,1:1,2:2,3:2,4:4,5:4,6:4,7:1,10:8,11:8,12:8}
for i in range(n_kv):
    k = rs(); t = u32()
    if t == 8:
        rs()
    elif t == 9:
        et = u32(); cnt = u64()
        if et == 8:
            for _ in range(cnt):
                rs()
        else:
            sz = ELEM_SZ[et]
            f.read(sz * cnt)  # 可能很大但流式
    elif t in ELEM_SZ:
        f.read(ELEM_SZ[t])
    else:
        raise ValueError('KV type %d at %d' % (t, f.tell()))

info_start = f.tell()
print('KV 区结束(tensor info 起点):', info_start)

# 解析 tensor info
tinfos = []
for i in range(n_t):
    name = rs()
    nd = u32()
    dims = [u64() for _ in range(nd)]
    typ = u32()
    toff = struct.unpack('<q', r(8))[0]
    tinfos.append((name, dims, typ, toff))

data_start_align = f.tell()
print('tensor info 区结束:', data_start_align)
print('--- tensor 列表 ---')
for name, dims, typ, toff in tinfos:
    print('  %-32s dims=%s typ=%d off=%d' % (name, dims, typ, toff))