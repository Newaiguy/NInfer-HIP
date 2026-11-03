import re
pat = re.compile(r"\[mtp-diag\] row=0 count=(\d+) accepted=(\d+) next=(\d+) width=(\d+) dw=(\d+) cap=(\d+) baseE=(\d+)")
for p in ["build/_pr30_dw1.txt","build/_pr61_dw1.txt","build/_p128k_dw1.txt"]:
    t = open(p,"rb").read().decode("utf-8","replace")
    rows = pat.findall(t)
    print("==", p, "rounds", len(rows))
    print("  acc:", "".join(a for _,a,_,_,_,_,_ in rows))
    print("  baseE first/last:", rows[0][6] if rows else "-", rows[-1][6] if rows else "-")
