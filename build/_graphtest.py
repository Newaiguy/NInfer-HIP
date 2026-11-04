import subprocess, os, statistics
cwd=r"D:\ninfer-hip-migrate\build"
model=r"E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer"
base=dict(os.environ); base["PATH"]=r"C:\Program Files\AMD\ROCm\7.2\bin;"+base["PATH"]; base["NINFER_STEP_T"]="1"
for exe in ["old6.exe","infer_mini_nordc.exe"]:
  for extra in (["--no-cuda-graph"],[]):
    cmd=[os.path.join(cwd,exe),model,"--tasks",r"..\tasks_long.txt","--ctx","16384","--max-new","60","--kv","rk4v4-e8"]+extra
    p=subprocess.run(cmd,capture_output=True,text=True,encoding="utf-8",errors="replace",env=base,cwd=cwd,timeout=600)
    ms=[float(l.split("ms=")[1]) for l in p.stderr.splitlines() if l.startswith("[step-t]")]
    print(exe,"graph" if not extra else "nograph","n",len(ms),"med",round(statistics.median(ms),2) if ms else None,flush=True)
