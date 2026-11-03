import json,struct
p=r"E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer"
f=open(p,"rb"); head=f.read(32)
n=struct.unpack("<I",head[8:12])[0]
js=json.loads(f.read(n).decode("utf-8"))
print("top",list(js.keys()))
b=js.get("bindings",{})
objs=js.get("objects",{})
print("bindings",len(b),"objects",len(objs) if isinstance(objs,(list,dict)) else "?")
keys=[k for k in b if ("draft" in k or "dflash" in k or "draft2" in k)]
print("draft-ish bindings",len(keys))
for k in sorted(keys)[:24]:
    v=b[k]
    s=json.dumps(v,ensure_ascii=False)
    print(k,"->",s[:220])
