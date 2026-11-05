
import os, subprocess, sys, glob
ROCM_BIN = r"C:\Program Files\AMD\ROCm\7.2\bin"
VCVARS = r"E:\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
ROOT = r"D:\ninfer-hip-migrate"
SRC = os.path.join(ROOT, "ninfer", "src")
INC = os.path.join(ROOT, "ninfer", "include")
LIB = os.path.join(ROOT, "ninfer", "third_party", "kvmem")
OUT = os.path.join(ROOT, "build_nordc", "kvmem")
os.makedirs(OUT, exist_ok=True)
bat = os.path.join(ROOT, "build_nordc", "_env.bat")
with open(bat, "w", newline="\r\n") as f:
    f.write(f'@echo off\ncall "{VCVARS}" >nul 2>&1\nset PATH=%PATH%;{ROCM_BIN}\nset\n')
r = subprocess.run(["cmd", "/c", bat], capture_output=True, text=True, errors="replace")
env = {}
for line in r.stdout.splitlines():
    if "=" in line:
        k, v = line.split("=", 1); env[k.upper()] = v
cl = None
for p in env.get("PATH", "").split(";"):
    if p and os.path.exists(os.path.join(p, "cl.exe")):
        cl = os.path.join(p, "cl.exe"); break
print("cl=", cl)
files = sorted(glob.glob(os.path.join(LIB, "src", "host", "*.cpp")))
ok = fail = 0
for f in files:
    obj = os.path.join(OUT, os.path.basename(f) + ".obj")
    cmd = [cl, "/std:c++20", "/O2", "/EHsc", "/Zc:__cplusplus", "/utf-8",
           "/I" + os.path.join(LIB, "include"), "/I" + SRC, "/I" + INC,
           "/I" + os.path.join(ROOT, "ninfer", "third_party"),
           "/I" + os.path.join(ROOT, "shim"),
           "/IC:\\Program Files\\AMD\\ROCm\\7.2\\include",
           "/D__HIP_PLATFORM_AMD__", "/DWIN32_LEAN_AND_MEAN", "/DNOMINMAX", "/DUTF8PROC_STATIC",
           "/c", f, "/Fo" + obj]
    r = subprocess.run(cmd, capture_output=True, text=True, errors="replace", env=env, timeout=1200)
    if r.returncode != 0:
        fail += 1
        out = (r.stderr or "") + "\n" + (r.stdout or "")
        errs = [l[:200] for l in out.splitlines() if "error" in l.lower()][:6]
        print("FAIL", os.path.basename(f)); [print("   ", e) for e in errs]
    else:
        ok += 1
print("ok=%d fail=%d" % (ok, fail))
