
import struct, json
p = r"E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer"
with open(p,'rb') as f:
    head = f.read(32); jl = struct.unpack('<Q', head[8:16])[0]
    meta = json.loads(f.read(jl))
objs = {o['id']: o for o in meta['objects']}
b = meta['bindings']
rows=[]
for name, val in b.items():
    if name.startswith('mtp/'):
        rows.append((name, val))
print("n mtp bindings:", len(rows))
for name, val in rows:
    s = json.dumps(val, ensure_ascii=False)
    # resolve object ids
    print(name, "->", s[:300])
