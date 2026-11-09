#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Link an arbitrary entry object + ninfer_hip.lib (nordc, no RDC)."""
import os
import subprocess
import sys

SRC = r"D:\ninfer-hip-migrate\ninfer\src"
INC = r"D:\ninfer-hip-migrate\ninfer\include"
SHIM = r"D:\ninfer-hip-migrate\shim"
OUT = r"D:\ninfer-hip-migrate\build_nordc"
ROCM_BIN = r"C:\Program Files\AMD\ROCm\7.2\bin"
VCVARS = r"E:\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"


def capture_env():
    bat = os.path.join(OUT, "_env.bat")
    with open(bat, "w", newline="\r\n") as handle:
        handle.write(f'@echo off\ncall "{VCVARS}" >nul 2>&1\nset PATH=%PATH%;{ROCM_BIN}\nset\n')
    result = subprocess.run(["cmd", "/c", bat], capture_output=True, text=True, errors="replace")
    env = {}
    for line in result.stdout.splitlines():
        if "=" in line:
            key, value = line.split("=", 1)
            env[key.upper()] = value
    return env


ENV = capture_env()
ENV["PATH"] = ENV.get("PATH", os.environ["PATH"])

obj = sys.argv[1] if len(sys.argv) > 1 else "serve_main.obj"
exe = sys.argv[2] if len(sys.argv) > 2 else r"D:\ninfer-hip-migrate\build\infer_serve_nordc.exe"
main_obj = os.path.join(OUT, obj)
if not os.path.exists(main_obj):
    print("ERROR: missing", main_obj)
    sys.exit(1)

flags = ["--offload-arch=gfx1201", "-mno-wavefrontsize64", "-std=c++20", "-O2",
         "-I" + SHIM, "-I" + SRC, "-I" + INC,
         "-D__HIP_PLATFORM_AMD__", "-D__CUDACC__",
         os.path.join(r"C:\Program Files\AMD\ROCm\7.2", "lib", "hipblas.lib"),
         os.path.join(r"C:\Program Files\AMD\ROCm\7.2", "lib", "rocblas.lib"),
         os.path.join(OUT, "ninfer_hip.lib"), main_obj, "-o", exe]

result = subprocess.run([os.path.join(ROCM_BIN, "hipcc.exe")] + flags,
                        capture_output=True, text=True, errors="replace", env=ENV, cwd=OUT,
                        timeout=5400)
text = (result.stderr or "") + (result.stdout or "")
os.makedirs(os.path.join(OUT, "logs"), exist_ok=True)
with open(os.path.join(OUT, "logs", "link_serve.log"), "w", encoding="utf8") as handle:
    handle.write(text)
if result.returncode != 0:
    lines = [line for line in text.splitlines() if "error" in line.lower()]
    print(f"link FAIL ({len(lines)} error lines); first 15:")
    for line in lines[:15]:
        print(" ", line[:200])
    sys.exit(1)
print("linked:", exe, "bytes=", os.path.getsize(exe) if os.path.exists(exe) else -1)
