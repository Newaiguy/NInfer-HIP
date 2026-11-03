import re
def load(p):
    out={}
    for ln in open(p, encoding="utf-8", errors="replace"):
        m=re.match(r"\[dbg\] (\S+) layer=(-?\d+) T=\d+ sum=(\S+) \|v\|=(\S+)", ln)
        if m: out.setdefault(m.group(1), []).append((m.group(3), m.group(4)))
    return out
a=load("build/_lay3.txt"); b=load("build/_lay4.txt")
print("tags a:", sorted(a.keys()))
for tag in ["attn-raw","gate","attn-out","x-add"]:
    va=a.get(tag,[]); vb=b.get(tag,[])
    print(f"{tag:9s} n={len(va)}/{len(vb)}")
    for i in range(min(3,len(va),len(vb))):
        s = "SAME" if va[i]==vb[i] else "DIFF"
        print(f"   [{i}] {s} sum={va[i][0]} |v|={va[i][1]}  vs  sum={vb[i][0]} |v|={vb[i][1]}")
