import os, glob, subprocess
SRC = r"D:\ninfer-hip-migrate\ninfer\src"
OUT = r"D:\ninfer-hip-migrate\build_nordc"
AR  = r"C:\Program Files\AMD\ROCm\7.2\bin\llvm-ar.exe"
bak = os.path.join(OUT, "ninfer_hip.lib.goldbak")

old = []
r = subprocess.run([AR, "t", bak], capture_output=True, text=True)
old = [m for m in r.stdout.split() if m]

disk = [os.path.basename(p) for p in glob.glob(os.path.join(OUT, "*")) if p.endswith(".o") or p.endswith(".obj")]
skip_prefix = ("probe", "bench", "test", "_", "tmp")
fresh = [d for d in disk if not d.startswith(skip_prefix)]

names = sorted(set(old) | set(fresh))
have = [n for n in names if os.path.exists(os.path.join(OUT, n))]
miss = [n for n in names if not os.path.exists(os.path.join(OUT, n))]
print("old=%d disk_fresh=%d union=%d have=%d missing=%d" % (len(old), len(fresh), len(names), len(have), len(miss)))
for m in miss[:10]:
    print("  missing:", m)

lib = os.path.join(OUT, "ninfer_hip.lib")
if os.path.exists(lib):
    os.remove(lib)
lst = os.path.join(OUT, "_members2.txt")
with open(lst, "w") as f:
    f.write("\n".join(have) + "\n")
r = subprocess.run([AR, "rcs", lib, "@" + lst], cwd=OUT, capture_output=True, text=True)
print("ar rc=", r.returncode, (r.stderr or "")[:200])
print("lib bytes=", os.path.getsize(lib) if os.path.exists(lib) else -1)
