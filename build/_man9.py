import json,codecs,collections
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
print('COMPONENTS:')
for k,v in m['components'].items():
    print(' ',k,'->',json.dumps(v)[:220])
o=m['objects'][0]
print('SAMPLE OBJECT:',json.dumps(o)[:300])
print('BINDINGS keys:',list(m['bindings'].keys()) if isinstance(m['bindings'],dict) else type(m['bindings']))
b=m['bindings']
for k,v in (b.items() if isinstance(b,dict) else []):
    print(' binding',k,'->',json.dumps(v)[:200])