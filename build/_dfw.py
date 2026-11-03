
import json,struct
p=r"E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer"
f=open(p,'rb')
h=f.read(64)
jlen=struct.unpack('<I',h[8:12])[0]
js=json.loads(f.read(jlen).decode('utf-8'))
objs=js['objects']
def find(oid):
    for i,o in enumerate(objs):
        if isinstance(o,dict) and o.get('id')==oid: return o
    return None
o=find('weight/000129')
print("obj keys",list(o.keys()) if o else None)
print({k:v for k,v in o.items() if k!='parts'} if o else None)
# data section base
print("json len",jlen,"head keys",list(js.keys()))
