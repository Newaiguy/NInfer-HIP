import json,struct
p=r"E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer"
f=open(p,"rb"); head=f.read(32); n=struct.unpack("<I",head[8:12])[0]
cfg=json.loads(f.read(n).decode("utf-8"))
ids=[o for o in cfg["objects"] if "proposal" in o.get("id","") or "dflash2" in o.get("id","")]
print("count",len(ids))
for o in ids[:14]:
    print(o.get("id"), o.get("format") or o.get("encoding"), o.get("shape"), o.get("bytes"))
