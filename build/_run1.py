
import os,subprocess,statistics
ROOT=r"D:\ninfer-hip-migrate"; BIN=os.path.join(ROOT,"build")
env=dict(os.environ); env["PATH"]="C:\\Program Files\\AMD\\ROCm\\7.2\\bin;"+env["PATH"]; env["NINFER_STEP_T"]="1"
p=subprocess.run([os.path.join(BIN,"infer_mini_nordc.exe"),r"E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer",
   "--tasks",os.path.join(ROOT,"tasks_long.txt"),"--ctx","16384","--max-new","600","--kv","rk4v4-e8"],
   capture_output=True,text=True,env=env,cwd=BIN,errors="replace")
print("rc",p.returncode)
print("STDOUT tail:",p.stdout[-600:])
print("STDERR tail:",p.stderr[-1200:])
ms=[float(l.split("ms=")[1]) for l in p.stderr.splitlines() if l.startswith("[step-t]")]
print("steps",len(ms),"median",statistics.median(ms) if ms else None)
