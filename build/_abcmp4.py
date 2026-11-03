import re
def load(p):
    out={}
    for ln in open(p, encoding="utf-8", errors="replace"):
        m=re.match(r"\[dbg\] (\S+) layer=(-?\d+) T=(\d+) sum=(\S+) \|v\|=(\S+)", ln)
        if m: out.setdefault(m.group(1), []).append((m.group(4), m.group(5)))
    return out
a=load("build/_lay3.txt"); b=load("build/_lay4.txt")
for tag in sorted(a.keys()):
    va,vb=a[tag],b.get(tag,[])
    n=min(len(va),len(vb))
    diffs=[i for i in range(n) if va[i]!=vb[i]]
    print(f"{tag:10s} n={len(va)}/{len(vb)} diffs={len(diffs)} first={diffs[:2]}")
    if diffs:
        i=diffs[0]; print(f"      [{i}] {va[i]} vs {vb[i]}")
