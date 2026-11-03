import os, subprocess, sys

# Compile ONE .cpp translation unit with clang (hipcc -x c++) instead of MSVC cl.exe.
# Required for ops/linear/gguf/*.cpp: MSVC resolves __nv_bfloat16 to the shim's
# struct __shim_nv_bf16, while the .cu side (clang) uses __hip_bfloat16, so MSVC-built
# objects reference symbols that no .cu object can ever define.
ROCM_BIN = r"C:/Program Files/AMD/ROCm/7.2/bin"
VCVARS = r"E:/Microsoft Visual Studio/2022/BuildTools/VC/Auxiliary/Build/vcvars64.bat"
OUT = "D:/ninfer-hip-migrate/build_nordc"
SRC = "D:/ninfer-hip-migrate/ninfer/src"

src_rel = sys.argv[1]
obj_name = os.path.relpath(os.path.join(SRC, src_rel), SRC).replace("\\", "_") + ".obj"
obj = os.path.join(OUT, obj_name)

bat = os.path.join(OUT, "_env.bat")
with open(bat, "w", newline="\r\n") as f:
    f.write(f'@echo off\ncall "{VCVARS}" >nul 2>&1\nset PATH=%PATH%;{ROCM_BIN}\nset\n')
r = subprocess.run(["cmd", "/c", bat], capture_output=True, text=True, errors="replace")
env = {}
for line in r.stdout.splitlines():
    if "=" in line:
        k, v = line.split("=", 1)
        env[k.upper()] = v

cmd = [os.path.join(ROCM_BIN, "hipcc.exe"), "--offload-arch=gfx1201", "-std=c++20", "-O2", "-D__CUDACC__",
       "-mno-wavefrontsize64",
       "-ID:/ninfer-hip-migrate/shim", "-I" + SRC, "-ID:/ninfer-hip-migrate/ninfer/include",
       "-ID:/ninfer-hip-migrate/ninfer/third_party",
       "-ID:/ninfer-hip-migrate/ninfer/third_party/ggml-quants/src",
       "-ID:/ninfer-hip-migrate/ninfer/third_party/ggml-quants/include",
       "-ID:/ninfer-hip-migrate/ninfer/third_party/cub",
       "-ID:/ninfer-hip-migrate/ninfer/third_party/llama-jinja",
       "-ID:/ninfer-hip-migrate/ninfer/third_party/spdlog/include",
       "-D__HIP_PLATFORM_AMD__", "-DGGML_USE_HIP", "-DRDNA4", "-DNINFER_HW_WMMMA",
       "-DNINFER_K_TILE", "-DNINFER_ACCEPT_FORCE_SINGLE",
       "-c", os.path.join(SRC, src_rel), "-o", obj]
r = subprocess.run(cmd, capture_output=True, text=True, errors="replace", env=env, timeout=3000)
print(f"rc={r.returncode} {obj_name}")
if r.returncode != 0:
    out = (r.stderr or "") + "\n" + (r.stdout or "")
    for line in out.splitlines():
        if "error" in line.lower():
            print(line[:250])
else:
    print("size", os.path.getsize(obj))