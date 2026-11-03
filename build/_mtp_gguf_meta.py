
import struct, sys, json
p = r"E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp.gguf"
f = open(p,'rb')
magic = f.read(4)
print("magic", magic)
ver = struct.unpack('<I', f.read(4))[0]
n_tensors, n_kv = struct.unpack('<QQ', f.read(16))
print("ver", ver, "n_tensors", n_tensors, "n_kv", n_kv)

def rd_str(f):
    n = struct.unpack('<Q', f.read(8))[0]
    return f.read(n).decode('utf-8', 'replace')

# gguf value types
def rd_val(f, t):
    if t == 0: return struct.unpack('<B', f.read(1))[0]
    if t == 1: return struct.unpack('<b', f.read(1))[0]
    if t == 2: return struct.unpack('<H', f.read(2))[0]
    if t == 3: return struct.unpack('<h', f.read(2))[0]
    if t == 4: return struct.unpack('<I', f.read(4))[0]
    if t == 5: return struct.unpack('<i', f.read(4))[0]
    if t == 6: return struct.unpack('<f', f.read(4))[0]
    if t == 7: return struct.unpack('<B', f.read(1))[0]
    if t == 8: return rd_str(f)
    if t == 9:
        at = struct.unpack('<I', f.read(4))[0]
        n = struct.unpack('<Q', f.read(8))[0]
        return [rd_val(f, at) for _ in range(n)]
    if t == 10: return struct.unpack('<Q', f.read(8))[0]
    if t == 11: return struct.unpack('<q', f.read(8))[0]
    if t == 12: return struct.unpack('<d', f.read(8))[0]
    raise ValueError(t)

kv = {}
for _ in range(n_kv):
    k = rd_str(f)
    t = struct.unpack('<I', f.read(4))[0]
    v = rd_val(f, t)
    kv[k] = v
print("n_kv parsed")
print("arch", kv.get("general.architecture"))
tensors = []
for _ in range(n_tensors):
    name = rd_str(f)
    n_dims = struct.unpack('<I', f.read(4))[0]
    dims = [struct.unpack('<Q', f.read(8))[0] for _ in range(n_dims)]
    tt = struct.unpack('<I', f.read(4))[0]
    off = struct.unpack('<Q', f.read(8))[0]
    tensors.append((name, dims, tt, off))
print("n_tensors parsed")
for t in tensors:
    print(t[0], t[1], "type", t[2], "off", t[3])
