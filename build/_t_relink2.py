import os, shutil, subprocess, sys, time, hashlib
B = r"D:\ninfer-hip-migrate\build"
EXE = os.path.join(B, "infer_mini_nordc.exe")
env = dict(os.environ); env["NINFER_NORDC"] = "1"; env["PYTHONIOENCODING"] = "utf-8"
t0 = time.time()
r = subprocess.run([sys.executable, r"D:\ninfer-hip-migrate\probe_rebuilt\link_exe.py"], cwd=r"D:\ninfer-hip-migrate", env=env, capture_output=True)
print("link %.1fs rc=%d" % (time.time()-t0, r.returncode), (r.stdout+r.stderr).decode("utf-8","replace").strip()[:200], flush=True)
def s(p):
    try: return "OK(%d)" % os.stat(p).st_size
    except Exception: return "MISS"
print("after link:", s(EXE), flush=True)
if os.path.exists(EXE):
    print("size", os.path.getsize(EXE), "mtime", time.strftime("%H:%M:%S", time.localtime(os.path.getmtime(EXE))), flush=True)
    for i in range(3):
        time.sleep(5); print("%5.1fs %s" % (time.time()-t0, s(EXE)), flush=True)
