
import re
txt = open(r"D:/ninfer-hip-migrate/build/_dbg30k_dw2.txt", encoding="utf-8", errors="replace").read()
m = re.search(r"===IDS[^=]*===\s*([0-9 \r\n]+)", txt)
ids = None
if m:
    ids = [int(x) for x in re.findall(r"\d+", m.group(1))]
print("IDS len:", None if ids is None else len(ids))
print("IDS head:", None if ids is None else ids[:12])
ing = re.findall(r"\[mtp-ingress\] r=(\d+) anchor=(\d+) frontier=(\d+) extent=(\d+) drafts=([0-9 ]+)", txt)
print("rounds:", len(ing))
base = 31080
if ids:
    for r,a,f,e,d in ing:
        f=int(f); a=int(a); e=int(e)
        ds=[int(x) for x in d.split()]
        res=[]
        for j,v in enumerate(ds[:max(e,1)]):
            tgt_idx = f + 1 + j - base
            tgt_idx2 = f + 2 + j - base
            o1 = ids[tgt_idx] if 0 <= tgt_idx < len(ids) else None
            o2 = ids[tgt_idx2] if 0 <= tgt_idx2 < len(ids) else None
            res.append(f"d{j}={v} vs p+{j+1}({o1}){'HIT' if v==o1 else '-'} p+{j+2}({o2}){'HIT' if v==o2 else '-'}")
        print(f"r={r} F={f} ext={e} " + " | ".join(res))
