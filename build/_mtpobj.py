
import json, struct, sys
p = r"E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer"
f = open(p, "rb")
magic = f.read(32)
n = struct.unpack("<Q", magic[8:16])[0]
f.seek(32)
hdr = f.read(n)
man = json.loads(hdr)
objs = man.get("objects") or {}
print("objects", len(objs))
# find mtp component objects
for k, v in list(objs.items()):
    s = json.dumps(v)
    if "000072" in s or "mtp" in k.lower():
        print(k, "->", s[:600])
