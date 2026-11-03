import json,struct
p=r"E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer"
f=open(p,"rb"); head=f.read(32); n=struct.unpack("<I",head[8:12])[0]
cfg=json.loads(f.read(n).decode("utf-8"))
print("top keys", list(cfg.keys()))
b=cfg["bindings"]
print("bindings type", type(b), list(b.keys())[:10] if isinstance(b,dict) else len(b))
def walk(o,path="",depth=0):
    if depth>3: return
    if isinstance(o,dict):
        for k,v in o.items():
            if "proposal" in k or "token_ids" in k:
                print("HIT",path+"/"+k, json.dumps(v,ensure_ascii=False)[:200])
            walk(v,path+"/"+k,depth+1)
    elif isinstance(o,list):
        for i,v in enumerate(o[:40]):
            walk(v,path+"/%d"%i,depth+1)
walk(b,"bindings")
