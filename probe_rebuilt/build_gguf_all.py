# -*- coding: utf-8 -*-
"""Compile all gguf/ggml HIP objects into build_nordc for the D-drive tree.

Usage: python build_gguf_all.py
- 30 ggml block kernels from ninfer/src/ops/linear/gguf/ggml_*.cu
- gguf_linear.cpp is compiled separately by compile_one.py (it includes ninfer headers).
These objects are then swapped into ninfer_hip.lib by swap_lib.py, one by one.
"""
import os
import subprocess
import sys
import glob

ROCM_BIN = r"C:\Program Files\AMD\ROCm\7.2\bin"
VCVARS = r"E:\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
OUT = r"D:\ninfer-hip-migrate\build_nordc"
SRC = r"D:\ninfer-hip-migrate\ninfer\src"
GGUF = os.path.join(SRC, "ops", "linear", "gguf")
QUANTS_INC = [r"D:\ninfer-hip-migrate\ninfer\third_party\ggml-quants\include",
              r"D:\ninfer-hip-migrate\ninfer\third_party\ggml-quants\src"]

bat = os.path.join(OUT, "_env.bat")
with open(bat, "w", newline="\r\n") as f:
    f.write(f'@echo off\ncall "{VCVARS}" >nul 2>&1\nset PATH=%PATH%;{ROCM_BIN}\nset\n')
r = subprocess.run(["cmd", "/c", bat], capture_output=True, text=True, errors="replace")
env = {}
for line in r.stdout.splitlines():
    if "=" in line:
        k, v = line.split("=", 1)
        env[k.upper()] = v
env["PATH"] = env.get("PATH", "") + ";" + os.environ["PATH"]

base = [os.path.join(ROCM_BIN, "hipcc.exe"), "--offload-arch=gfx1201",
        "-mno-wavefrontsize64", "-std=c++20", "-O2",
        "-D__HIP_PLATFORM_AMD__", "-D__CUDACC__", "-DGGML_USE_HIP", "-DRDNA4",
        "-I" + os.path.join(GGUF)] + ["-I" + i for i in QUANTS_INC]

files = sorted(glob.glob(os.path.join(GGUF, "ggml_*.cu")))
ok, fail = 0, []
for src in files:
    name = os.path.basename(src).replace(".cu", ".o")
    obj = os.path.join(OUT, "ops_linear_gguf_" + name)
    cmd = base + ["-c", src, "-o", obj]
    rr = subprocess.run(cmd, capture_output=True, text=True, errors="replace", env=env,
                        timeout=900)
    if rr.returncode == 0:
        ok += 1
    else:
        errs = [l for l in (rr.stderr or "").splitlines() if "error" in l.lower()][:4]
        fail.append((name, errs))
print(f"OK {ok}/{len(files)}  FAIL {len(fail)}")
for name, errs in fail:
    print(" ", name)
    for e in errs:
        print("     ", e[:200])
sys.exit(1 if fail else 0)