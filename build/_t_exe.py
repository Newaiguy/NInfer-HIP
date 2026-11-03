
import os, subprocess, sys
print("cwd", os.getcwd())
for p in ["build/infer_mini_nordc.exe", r"build\infer_mini_nordc.exe", os.path.abspath("build/infer_mini_nordc.exe")]:
    print(repr(p), os.path.exists(p), os.path.getsize(p) if os.path.exists(p) else "-")
try:
    r = subprocess.run(["build/infer_mini_nordc.exe"], capture_output=True, timeout=20)
    print("noenv rc", r.returncode, r.stdout[:80], r.stderr[:120])
except Exception as e:
    print("noenv EXC", type(e).__name__, e)
