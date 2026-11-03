import json, struct, sys, os

path = r"E:\ninfer-models\qwen3_8_27b_gsq_iq3s.ninfer"
size = os.path.getsize(path)
with open(path, "rb") as f:
    head = f.read(32)
    json_bytes = struct.unpack("<Q", head[8:16])[0]
    print("magic:", head[:8], "json_bytes:", json_bytes, "id:", head[16:32].hex())
    f.seek(32)
    hdr = json.loads(f.read(json_bytes))
print("top keys:", sorted(hdr.keys()))
objs = hdr.get("objects")
print("objects:", len(objs) if objs else None)
for o in (objs or []):
    name = o.get("id") or o.get("name")
    if name and "convolution" in str(name):
        print("CONV0:", {k: o.get(k) for k in ("id","shape","format","layout","offset","bytes","kind","role") if k in o})