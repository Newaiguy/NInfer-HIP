import os
d = r"D:\ninfer-hip-migrate\build"
names = [e.name for e in os.scandir(d)]
sel = [n for n in names if n.lower().startswith("infer")]
print("n_total", len(names))
for n in sorted(sel):
    p = os.path.join(d, n)
    try:
        st = os.stat(p); print("OK  ", n, st.st_size, os.path.isfile(p))
    except Exception as e:
        print("MISS", n, e.__class__.__name__)
low = {}
for n in names:
    low.setdefault(n.lower(), []).append(n)
dups = {k: v for k, v in low.items() if len(v) > 1}
print("case_dups", dups)
try:
    print("reparse", os.path.islink(d), os.path.realpath(d))
except Exception as e:
    print("reparse err", e)
