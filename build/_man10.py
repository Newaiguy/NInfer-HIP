import json,collections
p=r'E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer'
raw=open(p,'rb').read(6*1024*1024)
i=raw.find(b'{'); txt=raw[i:i+5000000].decode('utf-8','ignore')
d=0;end=None
for j,ch in enumerate(txt):
    if ch=='{': d+=1
    elif ch=='}':
        d-=1
        if d==0: end=j+1; break
m=json.loads(txt[:end])
objs={o['id']:o for o in m['objects']} if 'id' in m['objects'][0] else {}
b=m['bindings']
def objsize(o):
    x=objs.get(o)
    return (x or {}).get('bytes') or (x or {}).get('size') or 0
pref=collections.Counter(); pbytes=collections.Counter()
for k,v in b.items():
    p0=k.split('/')[0]
    pref[p0]+=1
    if isinstance(v,dict) and 'object' in v: pbytes[p0]+=objsize(v['object'])
    elif isinstance(v,dict) and 'parts' in v:
        for pt in v['parts']: pbytes[p0]+= (pt['range'][1]-pt['range'][0])
print('bindings by prefix:',dict(pref))
print('bindings bytes(GB):',{k:round(v/1e9,3) for k,v in pbytes.items()})
print('--- non-text bindings ---')
for k in b:
    if not k.startswith('text/'): print(' ',k)