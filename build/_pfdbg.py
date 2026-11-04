
import os,subprocess,sys,re
ROOT=r"D:\ninfer-hip-migrate"; PY=sys.executable
env=dict(os.environ); env["PATH"]="C:\\Program Files\\AMD\\ROCm\\7.2\\bin;"+env["PATH"]
env["NINFER_PROFILE_PREFILL"]="1"
MODEL=r"E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer"
cmd=[PY,os.path.join(ROOT,"probe_rebuilt","run_capture.py"),os.path.join(ROOT,r"build\infer_mini_nordc.exe"),MODEL,
     "--tasks",os.path.join(ROOT,"tasks_cp8km.txt"),"--ctx","131072","--max-new","1","--kv","rk4v4-e8"]
r=subprocess.run(cmd,cwd=ROOT,capture_output=True,text=True,env=env,errors="replace")
print("RC",r.returncode)
print("STDERR tail:"); print("\n".join((r.stderr or "").splitlines()[-25:]))
print("STDOUT tail:"); print("\n".join((r.stdout or "").splitlines()[-6:]))
