import struct, json, sys
path = r"E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer"
with open(path, "rb") as f:
    head = f.read(32)
jl = struct.unpack("<Q", head[8:16])[0]
f = open(path, "rb"); f.seek(32)
meta = json.loads(f.read(jl))
comps = meta.get("components", {})
print("components:", {k: (v.get("config",{}).get("architectures") if isinstance(v,dict) else None) for k,v in comps.items()})
objs = meta.get("objects", [])
print("objects:", len(objs))
by_kind = {}
for o in objs:
    k = (o.get("kind") or "?") + "/" + (o.get("format") or "?")
    by_kind[k] = by_kind.get(k, 0) + o.get("bytes", 0)
print("== per kind+format bytes ==")
for k,v in sorted(by_kind.items(), key=lambda x:-x[1])[:25]:
    print(f"  {k:40s} {v/1e6:10.1f} MB")
# per-component: object ids start with component name
from collections import defaultdict
comp_bytes = defaultdict(int)
for o in objs:
    cid = o.get("id","")
    comp = cid.split("/")[0]
    comp_bytes[comp] += o.get("bytes", 0)
print("== per component bytes ==")
for c,v in sorted(comp_bytes.items(), key=lambda x:-x[1]):
    print(f"  {c:15s} {v/1e9:8.3f} GB")
# binding-like: count weights per component
for c in sorted(comp_bytes):
    nw = sum(1 for o in objs if o.get("id","").startswith(c+"/") and o.get("kind")=="tensor")
    print(f"  {c}: tensors={nw}")
