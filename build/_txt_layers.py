import json, struct
from collections import defaultdict
path = r"E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer"
with open(path, "rb") as f:
    head = f.read(32)
jl = struct.unpack("<Q", head[8:16])[0]
f = open(path, "rb"); f.seek(32)
meta = json.loads(f.read(jl))
objs = {o["id"]: o for o in meta["objects"]}
binds = meta["bindings"]
print("total bindings", len(binds))
for lay in (0, 3):
    sel = [n for n in binds if n.startswith("text/layers/%d/" % lay)]
    print("=== text/layers/%d : %d bindings ===" % (lay, len(sel)))
    tot = 0
    for n in sorted(sel):
        t = binds[n]
        parts = t.get("parts") if isinstance(t, dict) else None
        if parts:
            b = sum(objs[p["object"]].get("bytes",0) for p in parts)
            names = [objs[p["object"]].get("shape") for p in parts]
            print("  %-46s PARTS=%d bytes=%.1fMB shapes=%s" % (n, len(parts), b/1e6, names))
        else:
            oid = t["object"] if isinstance(t, dict) else t
            o = objs[oid]
            b = o.get("bytes",0)
            print("  %-46s %-12s %s bytes=%.2fMB" % (n, o.get("format"), o.get("shape"), b/1e6))
        tot += b
    print("  layer total = %.3f GB" % (tot/1e9))
