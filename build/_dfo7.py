import json,struct
p=r"E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer"
f=open(p,"rb"); head=f.read(32); n=struct.unpack("<I",head[8:12])[0]
cfg=json.loads(f.read(n).decode("utf-8"))
objs={o["id"]:o for o in cfg["objects"]}
for wid in ["weight/001241","weight/001240"]:
    o=objs.get(wid)
    print(wid, json.dumps(o,ensure_ascii=False))
# read raw bytes of 1241 from the file (data area starts after JSON? offset field)
f.seek(0); 
head=f.read(32)
import struct as st
n=st.unpack("<I",head[8:12])[0]
data_start=32+n
o=objs["weight/001241"]
off=o["offset"]; nbytes=o["bytes"]
f.seek(data_start+off); blob=f.read(min(nbytes,64))
ids=st.unpack("<16i", blob[:64])
print("first16 ids", ids)
