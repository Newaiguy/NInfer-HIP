import json, struct
from collections import defaultdict
path = r"E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer"
with open(path, "rb") as f:
    head = f.read(32)
jl = struct.unpack("<Q", head[8:16])[0]
with open(path, "rb") as f:
    f.seek(32); meta = json.loads(f.read(jl))
objs = {o["id"]: o for o in meta["objects"]}
binds = meta["bindings"]

# deduped total for text
seen = set(); tot = 0
for n, t in binds.items():
    if not n.startswith("text/"): continue
    ids = [p["object"] for p in t.get("parts", [t])] if isinstance(t, dict) else [t]
    for oid in ids:
        if oid in seen: continue
        seen.add(oid); tot += objs[oid].get("bytes", 0)
print("text unique bytes = %.3f GB, unique objects=%d" % (tot/1e9, len(seen)))

# per-layer unique bytes
per = defaultdict(set)
for n, t in binds.items():
    if not n.startswith("text/layers/"): continue
    lay = int(n.split("/")[2])
    ids = [p["object"] for p in t.get("parts", [t])] if isinstance(t, dict) else [t]
    for oid in ids: per[lay].add(oid)
print("layers with bindings:", len(per))
layer_bytes = {}
for lay, ids in sorted(per.items()):
    b = sum(objs[i].get("bytes",0) for i in ids)
    layer_bytes[lay] = b
print("sum of all layers = %.3f GB" % (sum(layer_bytes.values())/1e9))
for lay in sorted(layer_bytes)[:8]:
    print("  layer %2d  %.1f MB  (%d tensors)" % (lay, layer_bytes[lay]/1e6, len(per[lay])))
print("  ...")
for lay in sorted(layer_bytes)[-4:]:
    print("  layer %2d  %.1f MB" % (lay, layer_bytes[lay]/1e6))

# global weight objects not under layers
other = defaultdict(int)
for n, t in binds.items():
    if not n.startswith("text/") or n.startswith("text/layers/"): continue
    ids = [p["object"] for p in t.get("parts", [t])] if isinstance(t, dict) else [t]
    for oid in ids:
        other[n] += objs[oid].get("bytes", 0)
print("--- non-layer text bindings ---")
for k, v in sorted(other.items(), key=lambda kv: -kv[1])[:12]:
    print("  %-40s %.3f GB" % (k, v/1e9))
print("non-layer total = %.3f GB" % (sum(other.values())/1e9))
