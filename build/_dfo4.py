import json,struct,re
p=r"E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer"
f=open(p,"rb"); head=f.read(32); n=struct.unpack("<I",head[8:12])[0]
raw=f.read(n).decode("utf-8")
cfg=json.loads(raw)
hits=[o.get("id") for o in cfg["objects"] if "token" in str(o.get("id"))]
print("obj token hits",hits[:8])
print("res keys sample", list(cfg.get("components",{}).get("text",{}).keys()))
print("proposal node", json.dumps(cfg.get("components",{}).get("text",{}).get("proposal"),ensure_ascii=False))
print("resources count", len(cfg.get("resources",{})) if isinstance(cfg.get("resources"),dict) else cfg.get("resources"))
r=cfg.get("resources")
if isinstance(r,dict):
    ks=[k for k in r if "proposal" in k or "token" in k]
    print("res hits",ks[:10])
    for k in ks[:4]: print(k, json.dumps(r[k],ensure_ascii=False)[:200])
