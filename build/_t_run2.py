import os, subprocess, sys
sys.path.insert(0, r"D:\ninfer-hip-migrate\probe_rebuilt")
import run_capture as rc
paths = [
  r"D:\ninfer-hip-migrate\build\infer_mini_nordc.exe",
  r"D:/ninfer-hip-migrate/build/infer_mini_nordc.exe",
  r"\\?\D:\ninfer-hip-migrate\build\infer_mini_nordc.exe",
  r"D:\ninfer-hip-migrate\build\_t_h1.exe",
]
for p in paths:
    try:
        st = os.stat(p)
        with open(p, "rb") as f:
            magic = f.read(2)
        print("STAT OK", p, st.st_size, magic)
    except Exception as e:
        print("STAT EXC", p, type(e).__name__, e)
env = rc.vc_env()
try:
    r = subprocess.run([r"D:/ninfer-hip-migrate/build/_t_h1.exe"], capture_output=True, env=env, timeout=60)
    print("RUN rc", r.returncode, (r.stdout + r.stderr).decode("utf-8","replace")[-200:])
except Exception as e:
    print("RUN EXC", type(e).__name__, e)
