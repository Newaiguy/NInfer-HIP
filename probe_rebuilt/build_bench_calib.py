# Build bench_bf16_gemm_calib.cu standalone with hipcc under the E: vcvars env.
import os, subprocess
ROCM_BIN = r"C:\Program Files\AMD\ROCm\7.2\bin"
VCVARS = r"E:\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
OUT = r"D:\ninfer-hip-migrate\build_nordc"
SRC_FULL = r"D:\ninfer-hip-migrate\probe_rebuilt\bench_bf16_gemm_calib.cu"
EXE = r"D:\ninfer-hip-migrate\build_nordc\bench_bf16_gemm_calib.exe"
bat = os.path.join(OUT, "_env.bat")
with open(bat, "w", newline="\r\n") as f:
    f.write(f'@echo off\ncall "{VCVARS}" >nul 2>&1\nset PATH=%PATH%;{ROCM_BIN}\nset\n')
r = subprocess.run(["cmd", "/c", bat], capture_output=True, text=True, errors="replace")
env = {}
for line in r.stdout.splitlines():
    if "=" in line:
        k, v = line.split("=", 1)
        env[k.upper()] = v
cmd = [os.path.join(ROCM_BIN, "hipcc.exe"), "--offload-arch=gfx1201", "-mno-wavefrontsize64",
       "-std=c++20", "-O2",
       r"-ID:\ninfer-hip-migrate\shim", "-I" + r"D:\ninfer-hip-migrate\ninfer\src",
       r"-ID:\ninfer-hip-migrate\ninfer\include", r"-ID:\ninfer-hip-migrate\ninfer\third_party",
       "-D__HIP_PLATFORM_AMD__", "-D__CUDACC__",
       SRC_FULL, "-o", EXE]
r = subprocess.run(cmd, capture_output=True, text=True, errors="replace", env=env, timeout=3000)
print(f"rc={r.returncode} {EXE}")
if r.returncode != 0:
    out = (r.stderr or "") + "\n" + (r.stdout or "")
    lines = out.splitlines()
    print(f"  total output lines: {len(lines)}")
    shown = 0
    for line in lines:
        if "error" in line.lower():
            print(line[:300]); shown += 1
            if shown > 40: break
    if shown == 0: print(out[-4000:])