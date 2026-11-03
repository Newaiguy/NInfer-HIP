
import json, struct
p = r"E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer"
f = open(p, "rb")
magic = f.read(32)
n = struct.unpack("<Q", magic[8:16])[0]
f.seek(32)
man = json.loads(f.read(n))
print("component keys:", list(man["components"].keys()))
for name in man["components"]:
    if name == "text": continue
    print("===", name)
    print(json.dumps(man["components"][name])[:1200])
