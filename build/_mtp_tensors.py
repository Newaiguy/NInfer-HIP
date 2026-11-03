import struct, json
p = r"E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer"
with open(p,'rb') as f:
    head = f.read(32); jl = struct.unpack('<Q', head[8:16])[0]
    meta = json.loads(f.read(jl))
objs = {o['id']: o for o in meta['objects']}
for oid in ('weight/000072','weight/000073'):
    print(oid, json.dumps(objs[oid], ensure_ascii=False)[:400])
