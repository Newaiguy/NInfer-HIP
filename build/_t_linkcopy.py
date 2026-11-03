import os, shutil, subprocess, sys, time
B = r"D:\ninfer-hip-migrate\build"
EXE = os.path.join(B, "infer_mini_nordc.exe")
env = dict(os.environ); env["NINFER_NORDC"] = "1"; env["PYTHONIOENCODING"] = "utf-8"
t0 = time.time()
r = subprocess.run([sys.executable, r"D:\ninfer-hip-migrate\probe_rebuilt\link_exe.py"], cwd=r"D:\ninfer-hip-migrate", env=env, capture_output=True)
print("link %.1fs rc=%d %s" % (time.time()-t0, r.returncode, (r.stdout+r.stderr).decode("utf-8","replace").strip()[:120]), flush=True)
tgt = {
  "build": EXE,
  "temp":  r"C:\Users\pc\AppData\Local\Temp\zz_eng_a.exe",
  "groot": r"G:\Qwen3-27B-Deploy\zz_eng_b.exe",
  "doc":   r"C:\Users\pc\Documents\zz_eng_c.exe",
}
for k, d in tgt.items():
    if d == EXE: continue
    try:
        shutil.copyfile(EXE, d); print("copied->", k, os.path.getsize(d), flush=True)
    except Exception as e:
        print("copy FAIL", k, type(e).__name__, e, flush=True)
for i in range(12):
    row = []
    for k, d in tgt.items():
        try: row.append("%s=OK(%d)" % (k, os.stat(d).st_size))
        except Exception: row.append("%s=MISS" % k)
    print("%5.1fs " % (time.time()-t0) + " ".join(row), flush=True)
    time.sleep(10)
