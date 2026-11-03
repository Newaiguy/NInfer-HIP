"""Count distinct hadamard_signs auxiliary objects in a NINFER v3 manifest."""
import json, struct, sys
from collections import Counter

path = sys.argv[1]
with open(path, "rb") as f:
    head = f.read(32)
    (mlen,) = struct.unpack("<Q", head[8:16])
    manifest = json.loads(f.read(mlen).decode("utf-8"))

uses = manifest.get("uses", [])
refs = Counter()
shapes = Counter()
for u in uses:
    aux = u.get("auxiliaries", {}) or {}
    for role, b in aux.items():
        if role == "hadamard_signs":
            obj = b.get("object", "?") if isinstance(b, dict) else str(b)
            refs[obj] += 1
            # binding may carry begin/end too
            if isinstance(b, dict):
                shapes[(b.get("begin", 0), b.get("end", 0))] += 1
print("hadamard_signs refs (object -> count):")
for o, c in refs.most_common(12):
    print(f"  {o}: {c}")
print("beg/end shapes:", dict(shapes))

# what objects exist with id auxiliary/*
objs = manifest.get("objects", [])
aux_objs = [o for o in objs if isinstance(o, dict) and str(o.get("id", "")).startswith("auxiliary/")]
print("total objects:", len(objs), " auxiliary/*:", len(aux_objs))
for o in aux_objs[:5]:
    print("  ", json.dumps({k: (str(v)[:50]) for k, v in o.items()}, ensure_ascii=False))