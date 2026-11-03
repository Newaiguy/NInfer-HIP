
import re
p = r"D:/ninfer-hip-migrate/build/_ing30k.txt"
txt = open(p, encoding="utf-8", errors="replace").read()
m = re.search(r"===IDS[^=]*===\s*([0-9 \r\n]+)", txt)
ids = [int(x) for x in re.findall(r"\d+", m.group(1))] if m else None
print("IDS:", ids)
ing = re.findall(r"\[mtp-ingress\] r=(\d+) anchor=(\d+) frontier=(\d+) extent=(\d+) drafts=([0-9 ]+)", txt)
print("rounds:", len(ing))
for line in txt.splitlines():
    if "finish=" in line or "mtp-diag" in line:
        print(line[:160])
