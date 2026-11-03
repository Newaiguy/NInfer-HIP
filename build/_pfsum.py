import re,collections
t=open(r'D:\ninfer-hip-migrate\build\_pf.txt',encoding='utf-8',errors='replace').read()
parts=t.split('===PF-64K===')
def summarize(txt,label):
    blocks=re.split(r'(?m)^\s*$', txt)
    print('==',label)
    # gather per-block totals
    cur={}
    agg=collections.Counter(); nb=0
    for line in txt.splitlines():
        m=re.match(r'^\s*([a-z0-9\-]+)\s+([0-9.]+) ms\s+x(\d+)', line)
        if m:
            name,ms,cnt=m.group(1),float(m.group(2)),int(m.group(3))
            cur[name]=(ms,cnt)
        elif re.search(r'total|chunk', line, re.I) and cur:
            nb+=1
            for k,(ms,c) in cur.items(): agg[k]+=ms
            cur={}
    print(' blocks',nb)
    for k,v in agg.most_common(12): print('  %-20s %9.1f ms'%(k,v))
    print('  TOTAL_ATTN', round(agg.get('mixer-attn',0),1), 'GDN', round(agg.get('mixer-gdn',0),1), 'MLP', round(agg.get('mlp',0),1))
summarize(parts[0],'32K')
summarize(parts[1],'64K')