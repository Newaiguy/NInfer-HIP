import os, subprocess, re, sys
ROCM_BIN = r"C:\Program Files\AMD\ROCm\7.2\bin"
VCVARS = r"E:\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
SRC = r"D:\ninfer-hip-migrate\ninfer\src"
OUT = r"D:\ninfer-hip-migrate\build_nordc"
target = r"D:\ninfer-hip-migrate\build\bench_vec_ks.cu"
exe = os.path.splitext(target)[0] + ".exe"
bat = os.path.join(OUT, "_env2.bat")
with open(bat, "w", newline="\r\n") as f:
    f.write(f'@echo off\ncall "{VCVARS}" >nul 2>&1\nset PATH=%PATH%;{ROCM_BIN}\nset\n')
r = subprocess.run(["cmd", "/c", bat], capture_output=True, text=True, errors="replace")
env = {}
for line in r.stdout.splitlines():
    if "=" in line:
        k, v = line.split("=", 1); env[k.upper()] = v
inc = [r"-ID:\ninfer-hip-migrate\shim", "-I" + SRC,
       r"-ID:\ninfer-hip-migrate\ninfer\include", r"-ID:\ninfer-hip-migrate\ninfer\third_party",
       r"-ID:\ninfer-hip-migrate\ninfer\third_party\ggml-quants\src",
       r"-ID:\ninfer-hip-migrate\ninfer\third_party\ggml-quants\include",
       r"-ID:\ninfer-hip-migrate\ninfer\third_party\cub",
       r"-ID:\ninfer-hip-migrate\ninfer\third_party\llama-jinja",
       r"-ID:\ninfer-hip-migrate\ninfer\third_party\spdlog\include"]
defs = ["-D__HIP_PLATFORM_AMD__", "-D__CUDACC__", "-DGGML_USE_HIP", "-DRDNA4",
        "-DNINFER_HW_WMMMA", "-DNINFER_K_TILE", "-DNINFER_ACCEPT_FORCE_SINGLE",
        "-DNINFER_VEC_DEBUG_OFF"]
cmd = [os.path.join(ROCM_BIN, "hipcc.exe"), "--offload-arch=gfx1201", "-mno-wavefrontsize64",
       "-std=c++20", "-O2"] + inc + defs + [
       os.path.join(r"C:\Program Files\AMD\ROCm\7.2", "lib", "hipblas.lib"),
       os.path.join(r"C:\Program Files\AMD\ROCm\7.2", "lib", "rocblas.lib"),
       os.path.join(OUT, "ninfer_hip.lib"), target, "-o", exe]
r = subprocess.run(cmd, capture_output=True, text=True, errors="replace", env=env, cwd=OUT, timeout=5400)
err = (r.stderr or "") + (r.stdout or "")
real = [l for l in err.splitlines() if re.search(r"\berror\b:", l)]
print("rc=", r.returncode, "real errors=", len(real))
for l in real[:25]: print(l[:300])
if not real: print(err[-2500:])
