
import os, subprocess, sys, re
ROOT=r"D:\ninfer-hip-migrate"; PY=sys.executable
env=dict(os.environ); env["PATH"]="C:\\Program Files\\AMD\\ROCm\\7.2\\bin;"+env["PATH"]
MODEL=r"E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer"
FILES=[("8k","tasks_cp8km.txt"),("16k","tasks_cp16km.txt"),("32k","tasks_cp32km.txt"),("64k","tasks_cp64km.txt")]
def run(exe,tasks):
    cmd=[PY,os.path.join(ROOT,"probe_rebuilt","run_capture.py"),exe,MODEL,"--tasks",os.path.join(ROOT,tasks),
         "--ctx","131072","--max-new","1","--kv","rk4v4-e8"]
    r=subprocess.run(cmd,cwd=ROOT,capture_output=True,text=True,env=env,errors="replace")
    m=re.search(r"prefill=([0-9.]+)",r.stdout or ""); d=re.search(r"decode=([0-9.]+)",r.stdout or "")
    return (m.group(1) if m else "?"), (d.group(1) if d else "?")
for tag in ("8k","16k","32k","64k"):
    tasks=dict(FILES)[tag]
    for name,exe in (("old6",os.path.join(ROOT,"build","old6.exe")),("cur",os.path.join(ROOT,"build","infer_mini_nordc.exe"))):
        p,d=run(exe,tasks)
        print("%s %s prefill=%s decode=%s"%(tag,name,p,d),flush=True)
