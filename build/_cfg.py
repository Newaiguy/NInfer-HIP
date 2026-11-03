
import json, struct
p = r"E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer"
f = open(p, "rb")
magic = f.read(32)
n = struct.unpack("<Q", magic[8:16])[0]
f.seek(32)
man = json.loads(f.read(n))
cfg = man["components"]["text"]["config"]
for k in sorted(cfg.keys()):
    if "rope" in k or "head" in k or "layer" in k or "norm" in k or "attn" in k or "dtype" in k:
        v = cfg[k]
        s = json.dumps(v)
        print(k, "=", s[:300])
