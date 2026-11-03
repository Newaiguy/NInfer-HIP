import os, shutil, subprocess, sys, time
sys.path.insert(0, r"D:\ninfer-hip-migrate\probe_rebuilt")
import run_capture as rc
env = rc.vc_env()
for k in ("SystemRoot","SYSTEMROOT"):
    env.setdefault(k, os.environ.get("SystemRoot", r"C:\WINDOWS"))
src = r"D:\ninfer-hip-migrate\build\infer_mini_nordc.exe"
dst = r"D:\ninfer-hip-migrate\build\zzrun_%d.exe" % (int(time.time()) % 100000)
try:
    shutil.copyfile(src, dst)
    print("copied", os.path.getsize(dst))
except Exception as e:
    print("copy EXC", e); raise SystemExit
try:
    p = subprocess.run([dst, r"E:\infer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer", "--tasks", "tasks_t500.txt", "--ctx", "4096", "--max-new", "2", "--kv", "rk4v4-e8"], capture_output=True, env=env, timeout=300)
    out = (p.stdout + p.stderr).decode("utf-8","replace")
    print("rc", p.returncode)
    print(out[-800:])
except Exception as e:
    print("run EXC", type(e).__name__, e)
