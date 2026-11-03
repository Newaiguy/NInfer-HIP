import json,struct
p=r'E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer'
f=open(p,'rb')
h=f.read(32)
jl=struct.unpack('<I',h[8:12])[0]
js=f.read(jl).decode('utf-8')
d=json.JSONDecoder().raw_decode(js)[0]
data0=32+jl
objs={o['id']:o for o in d['objects'] if 'id' in o}
o=objs['weight/000129']
print(o.get('shape'),o.get('format'),o.get('offset'),o.get('bytes'))
base=data0+o['offset']
f.seek(base+33095680)
b=f.read(320)
vals=struct.unpack('<160e',b)
print('g0..3',[round(v,5) for v in vals[0:4]])
print('g128..135',[round(v,5) for v in vals[128:136]])
print('g156..159',[round(v,5) for v in vals[156:160]])
print('max',max(vals),'min',min(vals))