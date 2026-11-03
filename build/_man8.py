import json,struct,collections,sys
p=r'E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer'
f=open(p,'rb'); head=f.read(32)
# find JSON length: framing.h -> magic 8 bytes + json len etc. brute force scan for b'{' after 8
f.seek(0); raw=f.read(4*1024*1024)
i=raw.find(b'{');
# locate end of json by decoding braces
import codecs
dec=codecs.getincrementaldecoder('utf-8')()
txt=raw[i:i+4000000].decode('utf-8','ignore')
d=0;end=None
for j,ch in enumerate(txt):
    if ch=='{': d+=1
    elif ch=='}':
        d-=1
        if d==0: end=j+1; break
m=json.loads(txt[:end])
print('keys',list(m.keys())[:12])
comps=m.get('components') or {}
print('components',{k:(v if isinstance(v,str) else type(v).__name__) for k,v in comps.items()} if isinstance(comps,dict) else comps)
objs=m.get('objects') or []
print('objects',len(objs))
pref=collections.Counter()
for o in objs:
    n=o.get('name') or o.get('id') or ''
    pref[n.split('/')[0]]+=1
print('by prefix',dict(pref))