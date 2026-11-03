import json,struct
p=r"E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer"
f=open(p,"rb"); head=f.read(32); n=struct.unpack("<I",head[8:12])[0]
cfg=json.loads(f.read(n).decode("utf-8"))
objs=cfg["objects"]
print("kinds", sorted({o.get("kind") for o in objs}))
nonres=[o for o in objs if o.get("kind")!="resource"]
print("nonres",len(nonres))
for o in nonres[:6]: print(json.dumps(o,ensure_ascii=False)[:220])
print("has bindings key", "bindings" in cfg, type(cfg.get("bindings")), len(cfg.get("bindings",[])) if isinstance(cfg.get("bindings"),list) else "")
b=cfg.get("bindings")
if isinstance(b,list) and b: print("binding sample", json.dumps(b[0],ensure_ascii=False)[:300])
