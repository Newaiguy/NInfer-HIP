import re,sys
def vals(p, tag):
    out=[]
    for ln in open(p, encoding="utf-8", errors="replace"):
        m=re.match(r"\[dbg\] (\S+) layer=(-?\d+) T=(\d+) sum=(\S+) \|v\|=(\S+)", ln)
        if m and m.group(1)==tag: out.append((m.group(4), m.group(5)))
    return out
for tag in ["attn-raw"]:
    for a,b,label in [("build/_grp0_a.txt","build/_grp0_b.txt","GROUP=0"),("build/_wm_a.txt","build/_wm_b.txt","ATTN_SIMT=0")]:
        try:
            va=vals(a,tag); vb=vals(b,tag)
        except FileNotFoundError as e:
            print(label,"MISSING",e); continue
        if not va or not vb:
            print(label,"n=",len(va),len(vb),"NO DBG OUTPUT"); continue
        diffs=[i for i in range(min(len(va),len(vb))) if va[i]!=vb[i]]
        print(f"{label:12s} n={len(va)}/{len(vb)} diffs={len(diffs)} first={diffs[:4]}")
        for i in (diffs[:2] if diffs else []):
            print(f"    [{i}] A sum={va[i][0]} |v|={va[i][1]}  vs  B sum={vb[i][0]} |v|={vb[i][1]}")
        print(f"    idx16 A={va[16] if len(va)>16 else None} B={vb[16] if len(vb)>16 else None}")
