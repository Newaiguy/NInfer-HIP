
import struct, json, numpy as np
ART = r"E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer"
fa=open(ART,'rb'); head=fa.read(32)
jl=struct.unpack('<Q',head[8:16])[0]
meta=json.loads(fa.read(jl))
objs={o['id']:o for o in meta['objects']}
for oid in ('weight/000895','weight/000896','weight/000897','weight/000898','weight/000899','weight/000900','weight/000901'):
    o=objs.get(oid)
    print(oid, json.dumps(o, ensure_ascii=False))
print()
print("provenance:", json.dumps(meta.get('provenance'), ensure_ascii=False)[:1500])
print()
print("files:", json.dumps(meta.get('files'), ensure_ascii=False)[:600])
print()
print("metadata:", json.dumps(meta.get('metadata'), ensure_ascii=False)[:800])
# try reading a small norm f32 at its offset
o=objs['weight/000896']
fa.seek(o['offset']); b=fa.read(min(o['bytes'],64))
print("raw first 64 bytes of 000896 at offset", o['offset'])
print(b[:64].hex())
arr=np.frombuffer(b[:32],dtype=np.float32)
print("as f32:", arr)
arr16=np.frombuffer(b[:32],dtype=np.float16)
print("as f16:", arr16)
