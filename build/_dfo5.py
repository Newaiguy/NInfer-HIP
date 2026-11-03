import json,struct
p=r"E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer"
f=open(p,"rb"); head=f.read(32); n=struct.unpack("<I",head[8:12])[0]
cfg=json.loads(f.read(n).decode("utf-8"))
c=cfg["components"]["text"]
res=c["resources"]
print("type",type(res), "len", len(res) if hasattr(res,'__len__') else "?")
if isinstance(res,dict):
    ks=list(res.keys())
    print("keys", ks[:12], "...", len(ks))
    for k in ks:
        if "proposal" in k or "token" in k: print("HIT",k, json.dumps(res[k],ensure_ascii=False)[:160])
else:
    print(json.dumps(res,ensure_ascii=False)[:600])
