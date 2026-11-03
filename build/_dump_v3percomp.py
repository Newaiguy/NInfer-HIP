import struct, json
path = r"E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer"
with open(path, "rb") as f:
    head = f.read(32)
jl = struct.unpack("<Q", head[8:16])[0]
f = open(path, "rb"); f.seek(32)
meta = json.loads(f.read(jl))
objs = meta.get("objects", [])
by_id = {o["id"]: o for o in objs}
binds = meta.get("bindings", {})
# group binding targets by component prefix (text/ mtp/ vision/ dflash2/)
from collections import defaultdict
comp_obj_bytes = defaultdict(int)
comp_obj_count = defaultdict(int)
seen = set()
for bname, target in binds.items():
    objrefs = []
    if isinstance(target, dict):
        for p in target.get("parts", [target]):
            objrefs.append(p["object"])
    else:
        objrefs = [target["object"]]
    for oid in objrefs:
        if oid in seen: continue
        seen.add(oid)
        o = by_id.get(oid, {})
        comp_obj_bytes[bname.split("/")[0]] += o.get("bytes", 0)
        comp_obj_count[bname.split("/")[0]] += 1
print("== bytes reachable per binding prefix ==")
for c in sorted(comp_obj_bytes, key=lambda k:-comp_obj_bytes[k]):
    print(f"  {c:12s} {comp_obj_bytes[c]/1e9:8.3f} GB  tensors={comp_obj_count[c]}")
print("unbound objects:", len(objs)-len(seen))
# also: how many weight/* objects does each component bind
for c in ("text","mtp","vision","dflash2"):
    n = sum(1 for b in binds if b.startswith(c+"/"))
    print(f"  {c}: bindings={n}")
