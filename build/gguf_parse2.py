# 健壮 GGUF 解析: 只解析到 tensor info, 全程流式, 定位数据区起点
import struct, sys
GG = r'D:\ninfer-hip-migrate\build\q38\Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp.gguf'
f = open(GG, 'rb')

def r(n):
    b = f.read(n)
    if len(b) < n:
        raise EOFError('want %d at %d' % (n, f.tell()))
    return b
def u64():
    return struct.unpack('<Q', r(8))[0]
def u32():
    return struct.unpack('<I', r(4))[0]
def s():
    ln = u64()
    if ln > 1 << 20:
        raise ValueError('bad string len %d at %d' % (ln, f.tell()))
    return r(ln).decode('utf-8', 'replace')

assert r(4) == b'GGUF'
ver = u32(); n_kv = u64(); n_t = u64()
print('GGUF v%d kv=%d tensors=%d' % (ver, n_kv, n_t))

ELEM = {0:1,1:1,2:2,3:2,4:4,5:4,6:4,7:1,10:8,11:8,12:8}
for i in range(n_kv):
    k = s(); t = u32()
    if t == 8:
        s()
    elif t == 9:
        et = u32(); cnt = u64()
        if et == 8:
            for _ in range(cnt):
                s()
        else:
            r(ELEM[et] * cnt)
    elif t in ELEM:
        r(ELEM[t])
    else:
        raise ValueError('kv type %d at %d' % (t, f.tell()))
kv_end = f.tell()
print('KV 区结束:', kv_end)

tinfos = []
for i in range(n_t):
    name = s()
    nd = u32()
    dims = [u64() for _ in range(nd)]
    typ = u32()
    toff = struct.unpack('<q', r(8))[0]
    tinfos.append((name, dims, typ, toff))
info_end = f.tell()
print('tensor info 结束:', info_end)
print('最后 tensor:', tinfos[-1][0], tinfos[-1][1], 'typ', tinfos[-1][2], 'off', tinfos[-1][3])

# 数据区起点 = 所有 tensor 里最小 offset 的绝对位置 = info_end 对齐到 32(默认)
# 规范: GGUF 数据区起点 = align_up(info_end, 32). 但可能不是第一个数据.
# 验证: output.weight off=0. 数据区起点 d0. 读它的 Q4_K 第一块检查合理性.
import numpy as np
for align in [32, 64, 256, 1024, 4096]:
    d0 = (info_end + align - 1) // align * align
    f.seek(d0)
    blk = f.read(144)
    d_raw = struct.unpack('<H', blk[0:2])[0]
    dmin_raw = struct.unpack('<H', blk[2:4])[0]
    d = np.float16(d_raw).astype(np.float32)
    dm = np.float16(dmin_raw).astype(np.float32)
    # 后 128 字节 qs: 合理的 q4_k 块 qs 是 0-15 的 nibble
    qs = np.frombuffer(blk[16:144], dtype=np.uint8)
    nib = np.concatenate([qs & 0xF, qs >> 4])
    print('align %5d: d0=%d d=%.6f dmin=%.6f qs_range=%d..%d' % (
        align, d0, d, dm, nib.min(), nib.max()))
