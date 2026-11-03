
import json,struct
p=r"E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer"
f=open(p,'rb')
head=f.read(32)
print("head bytes", head[:16])
jlen=struct.unpack('<I',head[8:12])[0]
print("jlen",jlen)
buf=f.read(jlen+16)
dec=json.JSONDecoder()
js,end=dec.raw_decode(buf.decode('utf-8',errors='ignore'))
print("consumed",end,"keys",list(js.keys()))
objs=js['objects']
print("n objects",len(objs),"sample",json.dumps(objs[0])[:300])
for o in objs:
    oid=o.get('id') if isinstance(o,dict) else None
    if oid in ('weight/000129','weight/001191'):
        print(json.dumps(o)[:500])
