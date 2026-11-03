import struct, sys, json

path = r'E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp.gguf'
f = open(path, 'rb')
magic = f.read(4)
ver = struct.unpack('<I', f.read(4))[0]
n_tensors = struct.unpack('<Q', f.read(8))[0]
n_kv = struct.unpack('<Q', f.read(8))[0]
print("magic", magic, "ver", ver, "tensors", n_tensors, "kv", n_kv)

def rstr():
    n = struct.unpack('<Q', f.read(8))[0]
    return f.read(n).decode('utf-8', 'replace')

def rval(t):
    if t == 8: return rstr()
    if t == 9:
        et = struct.unpack('<I', f.read(4))[0]; n = struct.unpack('<Q', f.read(8))[0]
        return [rval(et) for _ in range(n)]
    if t in (10, 11, 12): return f.read(8)
    if t in (0, 1, 7): return struct.unpack('<B', f.read(1))[0]
    if t in (2, 3): return struct.unpack('<h' if t == 2 else '<H', f.read(2))[0]
    if t in (4, 5): return struct.unpack('<i' if t == 4 else '<I', f.read(4))[0]
    if t in (6,): return struct.unpack('<f', f.read(4))[0]
    if t == 13: return struct.unpack('<d', f.read(8))[0]
    raise ValueError("kv type %d" % t)

meta = {}
for _ in range(n_kv):
    k = rstr(); t = struct.unpack('<I', f.read(4))[0]
    meta[k] = rval(t)

names = []
for _ in range(n_tensors):
    nm = rstr()
    nd = struct.unpack('<I', f.read(4))[0]
    dims = [struct.unpack('<Q', f.read(8))[0] for _ in range(nd)]
    tt = struct.unpack('<I', f.read(4))[0]
    off = struct.unpack('<Q', f.read(8))[0]
    names.append((nm, dims, tt, off))

blk = meta.get('qwen3_5.block_count') or meta.get('general.architecture')
print("block_count meta keys:", [k for k in meta if 'block' in k][:6], meta.get('qwen3_5.block_count'))
nextn = [n for n in names if 'nextn' in n[0]]
print("total tensors:", len(names))
print("nextn tensors:", len(nextn))
for nm, dims, tt, off in nextn:
    print("  ", nm, dims, "type", tt)
top = sorted(names, key=lambda x: -x[3])[:3]
print("max blk prefix:", sorted({n[0].split('.')[1] for n in names if n[0].startswith('blk.')}, key=lambda s: int(s) if s.isdigit() else -1)[-3:])
