
import struct, json
p = r"E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer"
with open(p,'rb') as f:
    head = f.read(32); jl = struct.unpack('<Q', head[8:16])[0]
    meta = json.loads(f.read(jl))
objs = {o['id']: o for o in meta['objects']}
comps = meta.get('components', {})
print("components:", list(comps.keys()))
mtp = comps.get('mtp')
if isinstance(mtp, dict):
    print("mtp keys:", list(mtp.keys()))
# find bindings referencing mtp prefix
binds = meta.get('bindings', [])
print("n_bindings:", len(binds), "sample:", json.dumps(binds[0], ensure_ascii=False)[:300] if binds else None)
for b in binds:
    name = b.get('name') or b.get('id') or ''
    if 'mtp' in str(name).lower() or 'mtp' in str(b).lower():
        print(json.dumps(b, ensure_ascii=False)[:600])
