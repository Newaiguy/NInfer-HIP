import os, glob, subprocess
SRC = r"D:\ninfer-hip-migrate\ninfer\src"
OUT = r"D:\ninfer-hip-migrate\build_nordc"
AR  = r"C:\Program Files\AMD\ROCm\7.2\bin\llvm-ar.exe"
bak = os.path.join(OUT, "ninfer_hip.lib.goldbak")

old = [m for m in subprocess.run([AR, "t", bak], capture_output=True, text=True).stdout.split() if m]

src_objs = []
for ext in (".cu", ".cpp"):
    for p in glob.glob(os.path.join(SRC, "**", "*" + ext), recursive=True):
        rel = os.path.relpath(p, SRC)
        name = rel.replace("\\", "_").replace("/", "_") + (".o" if rel.endswith(".cu") else ".obj")
        if os.path.exists(os.path.join(OUT, name)):
            src_objs.append(name)
src_objs = sorted(set(src_objs))

extra = [m for m in old if m not in set(src_objs) and os.path.exists(os.path.join(OUT, m))]
have = src_objs + extra
print("src_objs=%d extra_old=%d total=%d" % (len(src_objs), len(extra), len(have)))
print("extras:", ", ".join(extra[:12]))

lib = os.path.join(OUT, "ninfer_hip.lib")
if os.path.exists(lib):
    os.remove(lib)
lst = os.path.join(OUT, "_members3.txt")
with open(lst, "w") as f:
    f.write("\n".join(have) + "\n")
r = subprocess.run([AR, "rcs", lib, "@" + lst], cwd=OUT, capture_output=True, text=True)
print("ar rc=", r.returncode, (r.stderr or "")[:200])
print("lib bytes=", os.path.getsize(lib) if os.path.exists(lib) else -1)
