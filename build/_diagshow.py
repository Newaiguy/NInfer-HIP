import io
t=io.open(r"D:\ninfer-hip-migrate\build\_diag_type.txt",encoding="utf-8",errors="replace").read()
print("types:", [l.strip() for l in t.splitlines() if l.startswith("[mmq-type]")])
for l in t.splitlines():
    if l.startswith("===IDS") or l.startswith("===END"): print(l)
