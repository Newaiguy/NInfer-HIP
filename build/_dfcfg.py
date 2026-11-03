import io, json, struct
p=r"E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer"
f=open(p,"rb")
head=f.read(32)
print("magic",head[:8])
n=struct.unpack("<I",head[8:12])[0]
print("json_len_field",n)
raw=f.read(n)
try:
    cfg=json.loads(raw.decode("utf-8"))
except Exception as e:
    print("parse fail",e); raw2=f.read(200); print(raw2[:120]); raise SystemExit
def walk(d,path=""):
    if isinstance(d,dict):
        for k,v in d.items():
            if k.lower() in ("dflash2","draft","proposal","mtp"):
                print("== ",path+"/"+k, json.dumps(v,ensure_ascii=False)[:1500])
            else:
                walk(v,path+"/"+k)
walk(cfg)
print("top keys", list(cfg.keys())[:20])
