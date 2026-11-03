
import struct, json
ART = r"E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer"
fa=open(ART,'rb'); head=fa.read(32)
jl=struct.unpack('<Q',head[8:16])[0]
meta=json.loads(fa.read(jl))
print("top keys:", list(meta.keys()))
print("magic:", head[:8])
objs={o['id']:o for o in meta['objects']}
print("n objects:", len(objs))
# find bindings
def walk(o, path=""):
    if isinstance(o, dict):
        for k,v in o.items():
            walk(v, path+"/"+str(k))
    elif isinstance(o, list):
        for i,v in enumerate(o):
            walk(v, path+"[%d]"%i)
# print structure of components
comp = meta.get('components')
print("components type", type(comp))
if isinstance(comp, dict):
    for k,v in comp.items():
        print(" component", k, type(v), (list(v.keys())[:10] if isinstance(v,dict) else str(v)[:200]))
elif isinstance(comp, list):
    for v in comp:
        print(" component", json.dumps(v, ensure_ascii=False)[:300])
# search for 000072 references
s = json.dumps(meta, ensure_ascii=False)
import re
idxs=[m.start() for m in re.finditer('000072', s)]
print("refs to 000072:", len(idxs))
for i in idxs[:6]:
    print(" ...", s[max(0,i-400):i+200].replace("\n"," "))
