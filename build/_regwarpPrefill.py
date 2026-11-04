
import os,subprocess,sys,re
ROOT=r"D:\ninfer-hip-migrate"; PY=sys.executable
env=dict(os.environ); env["PATH"]="C:\\Program Files\\AMD\\ROCm\\7.2\\bin;"+env["PATH"]
MODEL=r"E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer"
for name,exe in (("regwarp",r"build\infer_mini_nordc.exe"),("old6",r"build\old6.exe")):
    cmd=[PY,os.path.join(ROOT,"probe_rebuilt","run_capture.py"),os.path.join(ROOT,exe),MODEL,
         "--tasks",os.path.join(ROOT,"tasks_cp32km.txt"),"--ctx","131072","--max-new","1","--kv","rk4v4-e8"]
    r=subprocess.run(cmd,cwd=ROOT,capture_output=True,text=True,env=env,errors="replace")
    txt=(r.stdout or "")+(r.stderr or "")
    p=re.search(r"prefill=([0-9.]+)",txt); f=re.search(r"finish=(\d+)",txt); g=re.search(r"gen=(\d+)",txt)
    print(name,"prefill",p.group(1) if p else "?","finish",f.group(1) if f else "?","gen",g.group(1) if g else "?",flush=True)
