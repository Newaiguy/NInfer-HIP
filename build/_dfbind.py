import json,struct,io,sys
p=r"E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer"
f=open(p,'rb')
head=f.read(32)
n=struct.unpack('<Q',head[24:32])[0]
js=json.loads(f.read(n).decode('utf-8'))
b=js.get('bindings',{})
objs=js.get('objects',{})
print("binding count",len(b))
keys=[k for k in b if 'draft' in k or 'dflash' in k]
for k in sorted(keys)[:40]:
    v=b[k]
    print(k,"->",v if not isinstance(v,dict) else {kk:v[kk] for kk in v if kk in ('weight','object','tensor','format','shape')})
