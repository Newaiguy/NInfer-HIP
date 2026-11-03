import os, glob, subprocess, sys
SRC = r"D:\ninfer-hip-migrate\ninfer\src"
OUT = r"D:\ninfer-hip-migrate\build_nordc"
AR  = r"C:\Program Files\AMD\ROCm\7.2\bin\llvm-ar.exe"

files = []
for ext in (".cu", ".cpp"):
    for p in glob.glob(os.path.join(SRC, "**", "*" + ext), recursive=True):
        files.append(os.path.relpath(p, SRC))
files = sorted(set(files))

objs, missing = [], []
for rel in files:
    stem = rel.replace("\\", "_").replace("/", "_")
    name = stem + (".o" if rel.endswith(".cu") else ".obj")
    if os.path.exists(os.path.join(OUT, name)):
        objs.append(name)
    else:
        missing.append(rel)

print("tus=%d objs_present=%d missing=%d" % (len(files), len(objs), len(missing)))
for m in missing[:10]:
    print("  missing:", m)

lib = os.path.join(OUT, "ninfer_hip.lib")
if os.path.exists(lib):
    os.remove(lib)
batch = os.path.join(OUT, "_members.txt")
with open(batch, "w") as f:
    f.write("\n".join(objs) + "\n")
r = subprocess.run([AR, "rcs", lib, "@" + batch], cwd=OUT, capture_output=True, text=True)
print("ar rc=", r.returncode, (r.stderr or "")[:300])
print("lib bytes=", os.path.getsize(lib) if os.path.exists(lib) else -1)
