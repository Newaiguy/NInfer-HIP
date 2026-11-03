
import re
p = r"D:/ninfer-hip-migrate/build/_ing30k.txt"
txt = open(p, encoding="utf-8", errors="replace").read()
m = re.search(r"===IDS[^=]*===\s*([0-9 \r\n]+)", txt)
ids = [int(x) for x in re.findall(r"\d+", m.group(1))] if m else None
print("IDS:", ids)
ing = re.findall(r"\[mtp-ingress\] r=(\d+) anchor=(\d+) frontier=(\d+) extent=(\d+) drafts=([0-9 ]+)", txt)
print("rounds:", len(ing))
for line in txt.splitlines():
    if "finish=" in line:
        print(line[:160])
base = 31080
hits = {1:0, 2:0, 3:0}
tot = 0
if ids:
    for r,a,f,e,d in ing:
        f=int(f); e=int(e); ds=[int(x) for x in d.split()]
        n = max(e,1)
        row=[]
        for j in range(0, min(n, 2)):
            v = ds[j]
            for off in (1,2,3):
                k = f - base + off + j
                if 0 <= k < len(ids) and ids[k] == v:
                    hits[off] += 1
                    row.append(f"d{j}={v} HIT@p+{off+j}")
            tot += 1
        print(f"r={r} F={f} e={e} " + (", ".join(row) if row else "miss"))
print("hits:", hits, "of", tot)
