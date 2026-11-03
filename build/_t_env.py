import os, sys, subprocess
sys.path.insert(0, r"D:\ninfer-hip-migrate\probe_rebuilt")
import run_capture as rc
env = rc.vc_env()
print("env items:", len(env))
print("has PATH:", "PATH" in env, "has SystemRoot:", "SystemRoot" in env or "SYSTEMROOT" in env)
print("OUT exists:", os.path.isdir(rc.OUT), rc.OUT)
bat = os.path.join(rc.OUT, "_env.bat")
print("envbat exists:", os.path.exists(bat))
r = subprocess.run(["cmd","/c","echo hi"], capture_output=True, env=env)
print("cmd echo rc", r.returncode, r.stdout[:40])
try:
    p = subprocess.run(["build/infer_mini_nordc.exe"], capture_output=True, env=env, timeout=10)
    print("engine rc", p.returncode)
except Exception as e:
    print("engine EXC", type(e).__name__, e)
    p = subprocess.run([os.path.abspath("build/infer_mini_nordc.exe")], capture_output=True, timeout=10)
    print("abs noenv rc", p.returncode)
