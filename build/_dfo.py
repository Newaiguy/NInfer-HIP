import json,struct
p=r"E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer"
f=open(p,"rb"); head=f.read(32); n=struct.unpack("<I",head[8:12])[0]
cfg=json.loads(f.read(n).decode("utf-8"))
objs=cfg["objects"]
print("objects type",type(objs), len(objs))
sample=objs[0] if isinstance(objs,list) else list(objs.items())[0]
print("sample",json.dumps(sample,ensure_ascii=False)[:300])
def find(d,pref):
    out=[]
    for o in (d if isinstance(d,list) else []):
        name=o.get("name") or o.get("path") or ""
        if name.startswith(pref): out.append((name,o.get("format"),o.get("shape")))
    return out
for pref in ("proposal/","dflash2/"):
    r=find(objs,pref)
    print("==",pref,len(r))
    for x in r[:8]: print("  ",x)
