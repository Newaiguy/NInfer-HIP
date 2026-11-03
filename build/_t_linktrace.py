import os, subprocess, sys, time
B = r"D:\ninfer-hip-migrate\build"
EXE = os.path.join(B, "infer_mini_nordc.exe")
env = dict(os.environ); env["NINFER_NORDC"] = "1"; env["PYTHONIOENCODING"] = "utf-8"
try:
    os.remove(EXE); print("removed old", flush=True)
except Exception as e:
    print("remove old:", e, flush=True)
t0 = time.time()
p = subprocess.Popen([sys.executable, r"D:\ninfer-hip-migrate\probe_rebuilt\link_exe.py"],
                     cwd=r"D:\ninfer-hip-migrate", env=env,
                     stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
import threading
lines = []
def rd():
    for ln in p.stdout:
        lines.append(ln.decode("utf-8", "replace").rstrip())
threading.Thread(target=rd, daemon=True).start()
alive = 0
while True:
    done = p.poll() is not None
    try:
        st = os.stat(EXE); s = "OK(%d)" % st.st_size
    except Exception as e:
        s = "MISS"
    print("%6.1fs rc=%s %s" % (time.time() - t0, p.poll(), s), flush=True)
    if done:
        alive += 1
        if alive > 20:
            break
    time.sleep(2)
print("LINKOUT:", " | ".join(lines[-4:]), flush=True)
