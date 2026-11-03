import re,collections
t=open(r'D:\ninfer-hip-migrate\build\_pfb.txt',encoding='utf-8',errors='replace').read()
cur={};agg=collections.Counter();nb=0
for line in t.splitlines():
    m=re.match(r'^\s*([a-z0-9\-]+)\s+([0-9.]+) ms\s+x(\d+)', line)
    if m: cur[m.group(1)]=float(m.group(2))
    elif re.search(r'total|chunk', line, re.I) and cur:
        nb+=1
        for k,v in cur.items(): agg[k]+=v
        cur={}
print('blocks',nb)
for k in ['mixer-attn','mixer-gdn','mlp','mixer-attn-end']: print(' ',k, round(agg.get(k,0),1))
tot=sum(agg.values()); print(' total',round(tot,1))