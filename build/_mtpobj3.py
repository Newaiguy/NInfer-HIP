
import json, struct
p = r"E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer"
f = open(p, "rb")
magic = f.read(32)
n = struct.unpack("<Q", magic[8:16])[0]
f.seek(32)
man = json.loads(f.read(n))
objs = man["objects"]
# mtp component binding
print("components:", json.dumps(man["components"])[:800])
cands = [o for o in objs if "mtp" in o["id"].lower()]
print("mtp ids:", len(cands))
for o in cands[:20]:
    print(json.dumps(o)[:400])
