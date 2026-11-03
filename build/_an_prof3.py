
import re,sys,collections
p=sys.argv[1]
txt=open(p,encoding='utf-8',errors='replace').read()
blocks=re.findall(r"\[prof\] prefill GPU timeline, total ([\d.]+) ms:(.*?)\[prefill-chunk\] cursor=(\d+) processed=(\d+) chunk_wall=([\d.]+) ms", txt, re.S)
print("blocks:",len(blocks))
rows=[]
for tot,body,cur,proc,wall in blocks:
    d={}
    for line in body.strip().splitlines():
        m=re.match(r"\s+([\w-]+)\s+([\d.]+) ms\s+x(\d+)", line)
        if m: d[m.group(1)]=(float(m.group(2)),int(m.group(3)))
    rows.append((int(cur),int(proc),float(wall),d))
for r in rows[:3]+rows[-3:]:
    print(r[0],r[1],"wall=%.0f"%r[2], {k:round(v[0]) for k,v in r[3].items() if k in ("mixer-attn","mixer-gdn","mlp")})
# steady state: skip first 3
st=rows[3:]
if st:
    n=len(st)
    print("steady avg wall=%.0f"%(sum(r[2] for r in st)/n), "tokens=%d"%st[0][1])
    for k in ("mixer-attn","mixer-gdn","mlp"):
        print("  %s avg=%.1f ms"%(k,sum(r[3].get(k,(0,0))[0] for r in st)/n))
