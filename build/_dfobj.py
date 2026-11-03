import json,struct
p=r"E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer"
f=open(p,"rb"); head=f.read(32)
n=struct.unpack("<I",head[8:12])[0]
js=json.loads(f.read(n).decode("utf-8"))
objs=js["objects"]
def show(oid):
    o=objs[oid] if isinstance(objs,dict) else next(x for x in objs if x.get("id")==oid)
    print(oid, json.dumps(o,ensure_ascii=False)[:500])
for oid in ["weight/000129","weight/001189","weight/001190","weight/001191","weight/001193","weight/001194"]:
    try: show(oid)
    except Exception as e: print(oid,"ERR",e)
