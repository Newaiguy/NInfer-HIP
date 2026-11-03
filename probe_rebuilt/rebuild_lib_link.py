# -*- coding: utf-8 -*-
"""Rebuild ninfer_hip.lib from every ninfer-source object in build_nordc (new where
present, legacy where a source failed to compile), then relink the mini exe.

The 12 sources that failed the full rebuild (cub include path, NVIDIA-only TMA
kernels, one mma intrinsic spelling) are not on the GGUF path; their legacy objects
in build_nordc are ABI-compatible because the Weight field added (input_columns) sits
at the end of the struct and shifts no earlier member.
"""
import os
import subprocess
import sys
import glob

OUT = r"D:\ninfer-hip-migrate\build_nordc"
SRC = r"D:\ninfer-hip-migrate\ninfer\src"
ROCM_BIN = r"C:\Program Files\AMD\ROCm\7.2\bin"
AR = os.path.join(ROCM_BIN, "llvm-ar.exe")
LIB = os.path.join(OUT, "ninfer_hip.lib")

def main():
    # every .cu / .cpp under ninfer/src -> expected object name
    expected = set()
    for ext, objext in ((".cu", ".o"), (".cpp", ".obj")):
        for p in glob.glob(os.path.join(SRC, "**", "*" + ext), recursive=True):
            rel = os.path.relpath(p, SRC)
            stem = rel.replace("\\", "_").replace("/", "_")
            expected.add(stem + objext)
    objs = []
    missing = []
    for name in sorted(expected):
        path = os.path.join(OUT, name)
        if os.path.exists(path):
            objs.append(path)
        else:
            missing.append(name)
    print(f"objects used: {len(objs)}  missing (source present, no object): {len(missing)}")
    for m in missing[:20]:
        print("  MISSING", m)
    if os.path.exists(LIB):
        os.remove(LIB)
    r = subprocess.run([AR, "rcs", LIB] + objs, capture_output=True, text=True,
                       errors="replace", timeout=1200)
    if r.returncode != 0:
        print("ar failed:", r.stderr[:800]); return 1
    print("lib rebuilt:", LIB, os.path.getsize(LIB))
    env = dict(os.environ)
    env["NINFER_NORDC"] = "1"
    r = subprocess.run([sys.executable, r"D:\ninfer-hip-migrate\probe_rebuilt\link_exe.py"],
                       capture_output=True, text=True, errors="replace", env=env, timeout=1800)
    tail = (r.stdout or "")[-600:] + ("\n" + (r.stderr or "")[-600:] if r.returncode else "")
    print(tail)
    return r.returncode

if __name__ == "__main__":
    sys.exit(main())