import re
def lines(p):
    out=[]
    for ln in open(p, encoding="utf-8", errors="replace"):
        if ln.startswith("[dbg]"): out.append(ln.rstrip())
    return out
a=lines("build/_lay3.txt"); b=lines("build/_lay4.txt")
print("total dbg lines", len(a), len(b))
n=min(len(a),len(b))
first=None
for i in range(n):
    if a[i]!=b[i]:
        first=i; break
print("first global diff at", first)
for j in range(max(0,(first or 0)-6), min(n,(first or 0)+4)):
    mark="DIFF" if a[j]!=b[j] else "same"
    print(f"{j:4d} {mark} A: {a[j]}")
    if a[j]!=b[j]: print(f"          B: {b[j]}")
