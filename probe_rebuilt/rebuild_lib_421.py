# Rebuild ninfer_hip.lib from the current build_nordc objects, using the pre_rcs 421-member
# manifest as the authoritative member list. Maps old legacy names (.o without .cu) to the
# fresh full_rebuild outputs (.cu.o) so no stale ABI object sneaks in. vec kernels use the
# debug-off variants. Fails if any member object is missing.
import os, subprocess, sys

OUT = r"D:\ninfer-hip-migrate\build_nordc"
AR = r"C:\Program Files\AMD\ROCm\7.2\bin\llvm-ar.exe"
BAK = os.path.join(OUT, "ninfer_hip.lib.pre_rcs.bak")

def main():
    r = subprocess.run([AR, "t", BAK], capture_output=True, text=True)
    members = [m for m in r.stdout.split() if m]
    use, unresolved = [], []
    for m in members:
        if "ggml_vec_" in m:
            # The full rebuild compiles vec kernels with -DNINFER_VEC_DEBUG_OFF into .cu.o,
            # so prefer that; fall back to the .debugoff.o experiment names only if .cu.o
            # is absent.
            stem = m[: -len(".cu.o")] if m.endswith(".cu.o") else (m[: -len(".o")] if m.endswith(".o") else m)
            cuo = stem + ".cu.o"
            if os.path.exists(os.path.join(OUT, cuo)):
                use.append(os.path.join(OUT, cuo)); continue
            dobj = stem + ".debugoff.o"
            if os.path.exists(os.path.join(OUT, dobj)):
                use.append(os.path.join(OUT, dobj)); continue
            unresolved.append(stem + ".cu.o / .debugoff.o"); continue
        if m.endswith(".o") and not m.endswith(".cu.o"):
            new = m[:-2] + ".cu.o"
            if os.path.exists(os.path.join(OUT, new)):
                use.append(os.path.join(OUT, new)); continue
        p = os.path.join(OUT, m)
        if os.path.exists(p):
            use.append(p); continue
        unresolved.append(m)
    if unresolved:
        print("unresolved members:", unresolved[:20]); return 1
    lib = os.path.join(OUT, "ninfer_hip.lib")
    if os.path.exists(lib):
        os.remove(lib)
    r = subprocess.run([AR, "rcs", lib] + use, capture_output=True, text=True)
    print(f"lib rebuilt: {len(use)} members, {os.path.getsize(lib)} bytes")
    if r.returncode:
        print(r.stderr[:800]); return 1
    return 0

if __name__ == "__main__":
    sys.exit(main())
