import os, subprocess
ROOT = r"D:\ninfer-hip-migrate"
def pick(*parts):
    for cand in ("ninfer", "infer"):
        p = os.path.join(ROOT, cand, *parts)
        if os.path.isdir(p): return p
    raise SystemExit("not found")
SRC = pick("src"); INC = pick("include"); TP = pick("third_party")
GGML_SRC = os.path.join(TP, "ggml-quants", "src")
SHIM = os.path.join(ROOT, "shim"); OUT = os.path.join(ROOT, "build_nordc")
ROCM_BIN = r"C:\Program Files\AMD\ROCm\7.2\bin"
ROCM_LIB = r"C:\Program Files\AMD\ROCm\7.2\lib"
VCVARS = r"E:\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
SRC_FULL = os.path.join(ROOT, "probe_rebuilt", "bench_vec_wall.cu")
OBJ = os.path.join(OUT, "bench_vec_wall.obj")
EXE = os.path.join(OUT, "bench_vec_wall.exe")
bat = os.path.join(OUT, "_env.bat")
with open(bat, "w", newline="\r\n") as f:
    f.write(f'@echo off\ncall "{VCVARS}" >nul 2>&1\nset PATH=%PATH%;{ROCM_BIN}\nset\n')
r = subprocess.run(["cmd", "/c", bat], capture_output=True, text=True, errors="replace")
env = {}
for line in r.stdout.splitlines():
    if "=" in line:
        k, v = line.split("=", 1); env[k.upper()] = v
def fwd(p): return p.replace("\\", "/")
HIPCC = os.path.join(ROCM_BIN, "hipcc.exe")

# step 1: compile only
c1 = [HIPCC, "--offload-arch=gfx1201", "-mno-wavefrontsize64", "-std=c++20", "-O2",
      "-I" + fwd(SHIM), "-I" + fwd(SRC), "-I" + fwd(INC), "-I" + fwd(TP), "-I" + fwd(GGML_SRC),
      "-D__HIP_PLATFORM_AMD__", "-D__CUDACC__", "-DGGML_USE_HIP", "-DRDNA4",
      "-DNINFER_HW_WMMMA", "-DNINFER_K_TILE", "-c", fwd(SRC_FULL), "-o", fwd(OBJ)]
r1 = subprocess.run(c1, capture_output=True, text=True, errors="replace", env=env, timeout=5400)
log = (r1.stderr or "") + (r1.stdout or "")
open(os.path.join(OUT, "logs", "bench_vec_wall_compile.log"), "w", encoding="utf8").write(log)
errs = [l for l in log.splitlines() if "error:" in l]
print("compile rc=", r1.returncode, "errors=", len(errs))
for l in errs[:10]: print("  ", l[:250])
if r1.returncode != 0: raise SystemExit(1)

# step 2: link (no source inputs -> clang will treat .lib as linker inputs)
c2 = [HIPCC, "--offload-arch=gfx1201", "-mno-wavefrontsize64", "-std=c++20", "-O2",
      "-I" + fwd(SHIM), "-I" + fwd(SRC), "-I" + fwd(INC), "-I" + fwd(TP),
      "-D__HIP_PLATFORM_AMD__", "-D__CUDACC__",
      fwd(os.path.join(ROCM_LIB, "hipblas.lib")),
      fwd(os.path.join(ROCM_LIB, "rocblas.lib")),
      fwd(os.path.join(OUT, "ninfer_hip.lib")),
      fwd(OBJ), "-o", fwd(EXE)]
r2 = subprocess.run(c2, capture_output=True, text=True, errors="replace", env=env, timeout=5400)
log2 = (r2.stderr or "") + (r2.stdout or "")
open(os.path.join(OUT, "logs", "bench_vec_wall_link.log"), "w", encoding="utf8").write(log2)
print("link rc=", r2.returncode, "exe=", os.path.exists(EXE), os.path.getsize(EXE) if os.path.exists(EXE) else 0)
if r2.returncode != 0:
    for l in [l for l in log2.splitlines() if "error" in l.lower()][:15]: print("  ", l[:250])
