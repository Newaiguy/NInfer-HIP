
import struct, json
p = r"E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer"
with open(p,'rb') as f:
    head = f.read(32); jl = struct.unpack('<Q', head[8:16])[0]
    meta = json.loads(f.read(jl))
objs = {o['id']: o for o in meta['objects']}
print("top meta keys:", list(meta.keys()))
mtp = meta['components']['mtp']
print("mtp:", json.dumps(mtp, ensure_ascii=False)[:800])
for k in meta.keys():
    v = meta[k]
    if isinstance(v, dict):
        print("--", k, "dict keys:", list(v.keys())[:10], "len", len(v))
