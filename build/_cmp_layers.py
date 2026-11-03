
import struct, sys, os, math

def load(path):
    recs = []
    with open(path,'rb') as f:
        data = f.read()
    off = 0
    while off + 72 <= len(data):
        hdr = data[off:off+72]
        tag = hdr[0:15].split(b'\x00')[0].decode('latin1')
        d, layer, t = struct.unpack('<iii', hdr[60:72])
        off += 72
        n = d*t*2
        if off + n > len(data): break
        recs.append((tag, layer, d, t, data[off:off+n]))
        off += n
    return recs

def f16(b):
    v = struct.unpack('<%de'%0, b'') if False else None
    return None

import numpy as np
def col0(b, d):
    a = np.frombuffer(b[:d*2], dtype='<u2').astype(np.uint32) << 16
    return a.view(np.float32)

ar = load(sys.argv[1])
vf = load(sys.argv[2])
print("ar recs", len(ar), "vf recs", len(vf))

def first_by(recs, t):
    out = {}
    order = []
    for tag, layer, d, tt, b in recs:
        if tt != t: continue
        k = (tag, layer)
        if k not in out:
            out[k] = (d, b); order.append(k)
    return out, order

ta = int(sys.argv[3]) if len(sys.argv) > 3 else 1
tb = int(sys.argv[4]) if len(sys.argv) > 4 else 4
A, oa = first_by(ar, ta)
V, ov = first_by(vf, tb)
print("ar keys", len(A), "vf keys", len(V))
common = [k for k in oa if k in V]
print("common", len(common))
for k in common[:200]:
    da, ba = A[k]; dv, bv = V[k]
    if da != dv:
        print("DIM MISMATCH", k, da, dv); continue
    a = col0(ba, da); v = col0(bv, dv)
    diff = np.abs(a-v)
    mx = float(diff.max()); mean = float(diff.mean())
    rel = mx / (float(np.abs(a).max())+1e-9)
    flag = "  <<< DIFF" if rel > 1e-3 else ""
    print("%-8s L%-3d n=%d maxdiff=%.6g mean=%.6g rel=%.3g%s" % (k[0], k[1], da, mx, mean, rel, flag))
