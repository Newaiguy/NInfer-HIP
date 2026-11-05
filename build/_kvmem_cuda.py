
import os, subprocess, glob
ROCM_BIN = r"C:\Program Files\AMD\ROCm\7.2\bin"
VCVARS = r"E:\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
ROOT = r"D:\ninfer-hip-migrate"
SRC = os.path.join(ROOT, "ninfer", "src"); INC = os.path.join(ROOT, "ninfer", "include")
LIB = os.path.join(ROOT, "ninfer", "third_party", "kvmem"); OUT = os.path.join(ROOT, "build_nordc", "kvmem")
bat = os.path.join(ROOT, "build_nordc", "_env.bat")
r = subprocess.run(["cmd", "/c", bat], capture_output=True, text=True, errors="replace")
env = {}
for line in r.stdout.splitlines():
    if "=" in line: k, v = line.split("=", 1); env[k.upper()] = v
for f in sorted(glob.glob(os.path.join(LIB, "src", "cuda", "*.cu"))):
    obj = os.path.join(OUT, os.path.basename(f) + ".o")
    cmd = [os.path.join(ROCM_BIN, "hipcc.exe"), "--offload-arch=gfx1201", "-mno-wavefrontsize64",
           "-std=c++20", "-O2",
           "-I" + os.path.join(ROOT, "shim"), "-I" + SRC, "-I" + INC,
           "-I" + os.path.join(ROOT, "ninfer", "third_party"),
           "-I" + os.path.join(LIB, "include"),
           "-D__HIP_PLATFORM_AMD__", "-D__CUDACC__", "-DGGML_USE_HIP", "-DRDNA4", "-c", f, "-o", obj]
    r = subprocess.run(cmd, capture_output=True, text=True, errors="replace", env=env, timeout=1800)
    print(os.path.basename(f), "rc=", r.returncode)
    if r.returncode != 0:
        errs = [l[:200] for l in ((r.stderr or "") + (r.stdout or "")).splitlines() if "error" in l.lower()][:10]
        [print("  ", e) for e in errs]
