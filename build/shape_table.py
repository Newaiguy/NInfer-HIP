
import json, collections
ts=json.load(open(r'D:\ninfer-hip-migrate\build\gguf_dir.json'))
agg=collections.Counter(); info={}
for t in ts:
    n=t['name']; n=n.replace('.weight','')
    if n.startswith('blk.'):
        suf=n.split('.',2)[2]
    elif n.startswith('nextn.'):
        suf='nextn.'+n.split('.',1)[1]
    else:
        suf=n
    key=(suf,t['type'])
    agg[key]+=1
    info[key]=(t['k'],t['rows'],t['rowbytes'],t['bytes'])
rows=[]
for key,c in agg.items():
    k,r,rb,b=info[key]
    rows.append((key[0],key[1],c,k,r,rb,b*c))
rows.sort(key=lambda x:-x[6])
tot=0
for suf,ty,c,k,r,rb,b in rows:
    tot+=b
    print(f'{suf:20s} {ty:8s} n={c:3d} k={k:6d} rows={r:7d} rb={rb:6d} totMB={b/1048576:8.1f} pct={100*b/tot if tot else 0:5.1f}')
print('TOTAL MB', tot/1048576)
