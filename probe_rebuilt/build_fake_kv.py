# Build decode_t1_wmma_launch.cu with NINFER_FAKE_KV (speed-test diagnostic).
import os, subprocess, sys
ROCM_BIN = r"C:\Program Files\AMD\ROCm\7.2\bin"
VCVARS = r"E:\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
OUT = r"D:\ninfer-hip-migrate\build_nordc"
SRC = r"D:\ninfer-hip-migrate\ninfer\src"
SHIM = r"D:\ninfer-hip-migrate\shim"
INC = r"D:\ninfer-hip-migrate\ninfer\include"
TP = r"D:\ninfer-hip-migrate\ninfer\third_party"
bat = os.path.join(OUT, "_env.bat")
with open(bat, "w", newline="\r\n") as f:
    f.write(f'@echo off\ncall "{VCVARS}" >nul 2>&1\nset PATH=%PATH%;{ROCM_BIN}\nset\n')
r = subprocess.run(["cmd", "/c", bat], capture_output=True, text=True, errors="replace")
env = {}
for line in r.stdout.splitlines():
    if "=" in line:
        k, v = line.split("=", 1)
        env[k.upper()] = v
rel = r"ops\softmax_attention\dense\causal_cache\decode_t1_wmma_launch.cu"
obj = os.path.join(OUT, "softmax_attention_dense_causal_cache_decode_t1_wmma_launch.cu.o")
cmd = [os.path.join(ROCM_BIN, "hipcc.exe"), "--offload-arch=gfx1201", "-mno-wavefrontsize64",
       "-std=c++20", "-O2",
       r"-ID:\ninfer-hip-migrate\shim", "-I" + SRC, r"-ID:\ninfer-hip-migrate\ninfer\include",
       r"-ID:\ninfer-hip-migrate\ninfer\third_party",
       r"-ID:\ninfer-hip-migrate\ninfer\third_party\cub",
       r"-ID:\ninfer-hip-migrate\ninfer\third_party\llama-jinja",
       r"-ID:\ninfer-hip-migrate\ninfer\third_party\spdlog\include",
       "-D__HIP_PLATFORM_AMD__", "-D__CUDACC__", "-DNINFER_HW_WMMMA", "-DNINFER_FAKE_WMMA", "-c",
       os.path.join(SRC, rel), "-o", obj]
r = subprocess.run(cmd, capture_output=True, text=True, errors="replace", env=env, timeout=3000)
print(f"rc={r.returncode}")
if r.returncode != 0:
    out = (r.stderr or "") + "\n" + (r.stdout or "")
    lines = out.splitlines()
    print(f"  total output lines: {len(lines)}")
    for line in lines:
        if "error" in line.lower():
            print(line[:300])