import re, collections
paths={}; agg=collections.defaultdict(list)
for line in [l.rstrip() for l in open(r"D:\ninfer-hip-migrate\build\_probe2.txt",encoding="utf-8",errors="replace")]:
    m=re.search(r"\[ggufpath\] n=\d+ gate=(\d+) up=(\d+) k1=(\d+) k2=(\d+) fast=(\d)",line)
    if m:
        paths[(int(m.group(1)),int(m.group(2)))]=(int(m.group(3)),int(m.group(4)),int(m.group(5)))
        continue
    m=re.search(r"\[ffncall\] i=(\d+) t=(\d+) gt=(\d+) ut=(\d+) gu=([-\d.]+)",line)
    if m and int(m.group(2))==1 and int(m.group(1))>0:
        agg[(int(m.group(3)),int(m.group(4)))].append(float(m.group(5)))
rows=17408
print(f"{'gt':>3} {'ut':>3} {'n':>4} {'gu_ms':>7} {'MB':>7} {'GB/s':>7} {'Tw/s':>6} fast")
for k,v in sorted(agg.items(),key=lambda x:-sum(x[1])):
    if k not in paths: continue
    k1,k2,fast=paths[k]; b=rows*(k1+k2); mean=sum(v)/len(v)
    print(f"{k[0]:3d} {k[1]:3d} {len(v):4d} {mean:7.4f} {b/1e6:7.2f} {b/(mean*1e-3)/1e9:7.1f} {(rows*5120*2)/(mean*1e-3)/1e12:6.2f} {fast}")