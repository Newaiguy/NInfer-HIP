import re
def load(p):
    out={}
    for ln in open(p, encoding="utf-8", errors="replace"):
        m=re.match(r"\[dbg\] (\S+) layer=(-?\d+) T=(\d+) sum=(\S+) \|v\|=(\S+)", ln)
        if m: out.setdefault(m.group(1), []).append((m.group(2), m.group(3), m.group(3), m.group(4), m.group(5)))
    return out
a=load("build/_lay3.txt"); b=load("build/_lay4.txt")
for tag in ["attn-raw","gate","attn-out","x-add","mlp","gdn"]:
    va=a.get(tag,[]); vb=b.get(tag,[])
    diffs=[i for i in range(min(len(va),len(vb))) if va[i][3:]!=vb[i][3:]]
    print(f"{tag:9s} n={len(va)} diffs={len(diffs)} first={diffs[:3]}")
    for i in diffs[:2]:
        print(f"    [{i}] T={va[i][1]} A sum={va[i][3]} |v|={va[i][4]}")
        print(f"        B sum={vb[i][3]} |v|={vb[i][4]}")
