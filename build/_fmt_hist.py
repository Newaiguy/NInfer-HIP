import struct, json
from collections import Counter, defaultdict
path = r"E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer"
with open(path, "rb") as f:
    head = f.read(32)
jl = struct.unpack("<Q", head[8:16])[0]
f = open(path, "rb"); f.seek(32)
meta = json.loads(f.read(jl))
objs = {o["id"]: o for o in meta.get("objects", [])}
binds = meta.get("bindings", {})
def objrefs(target):
    if isinstance(target, dict):
        return [p["object"] for p in target.get("parts", [target])]
    return [target["object"]]
hist = defaultdict(Counter)
for bname, target in binds.items():
    comp = bname.split("/")[0]
    for oid in objrefs(target):
        o = objs.get(oid, {})
        fmt = o.get("format") or o.get("qtype") or (o.get("layout") if isinstance(o.get("layout"), str) else None)
        hist[comp][str(fmt)] += 1
for comp in hist:
    print(comp, dict(hist[comp].most_common(12)))
print()
print("--- mtp bindings ---")
for bname, target in binds.items():
    if bname.startswith("mtp/"):
        for oid in objrefs(target):
            o = objs.get(oid, {})
            print(bname, oid, json.dumps({k:v for k,v in o.items() if k not in ("id",)}, ensure_ascii=False)[:220])
