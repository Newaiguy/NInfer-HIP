
import struct, json, numpy as np
ART = r"E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer"
fa=open(ART,'rb'); head=fa.read(32)
jl=struct.unpack('<Q',head[8:16])[0]
print("head[0:8]", head[:8], "head[8:16]", struct.unpack('<Q',head[8:16])[0], "head[16:24]", struct.unpack('<Q',head[16:24])[0], "head[24:32]", struct.unpack('<Q',head[24:32])[0])
js=fa.read(jl); meta=json.loads(js)
end=32+jl
print("json end", end, "file size", 15017456896)
print("bytes at json end (16):", fa.read(16).hex())
objs=meta['objects']
offs=[o['offset'] for o in objs]
print("min offset", min(offs), "max", max(offs))
# find object with min offset
mo=min(objs, key=lambda o:o['offset'])
print("first object", json.dumps(mo, ensure_ascii=False))
# all objects sorted by offset: check contiguity
so=sorted(objs, key=lambda o:o['offset'])
bad=0
for a,b in zip(so,so[1:]):
    if a['offset']+a['bytes'] != b['offset']:
        bad+=1
        if bad<=5: print("gap:", a['id'], a['offset'], a['bytes'], "->", b['id'], b['offset'], "delta", b['offset']-(a['offset']+a['bytes']))
print("non-contiguous pairs:", bad)
print("last:", so[-1]['id'], so[-1]['offset'], so[-1]['bytes'], "end", so[-1]['offset']+so[-1]['bytes'])
