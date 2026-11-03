
import json, struct
p = r"E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer"
f = open(p, "rb")
magic = f.read(32)
n = struct.unpack("<Q", magic[8:16])[0]
f.seek(32)
man = json.loads(f.read(n))
print("top keys:", list(man.keys()))
objs = man["objects"]
print("type objects:", type(objs))
if isinstance(objs, dict):
    ks = list(objs.keys())[:3]
    for k in ks: print(k, json.dumps(objs[k])[:300])
else:
    print(json.dumps(objs[:3])[:600])
