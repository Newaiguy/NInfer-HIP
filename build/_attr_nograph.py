import subprocess, os, statistics
cwd=r"D:\ninfer-hip-migrate\build"
model=r"E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer"
base=dict(os.environ); base["PATH"]=r"C:\Program Files\AMD\ROCm\7.2\bin;"+base["PATH"]; base["NINFER_STEP_T"]="1"
variants=[("full",{}),("skipMLP",{"NINFER_SKIP_MLP":"1"}),("skipMIXER",{"NINFER_SKIP_MIXER":"1"}),
          ("skipGDNPROJ",{"NINFER_SKIP_GDNPROJ":"1"}),("skipATTN",{"NINFER_SKIP_ATTN":"1"})]
for exe in ["old6.exe","infer_mini_nordc.exe"]:
  for name,extra in variants:
    env=dict(base); env.update(extra)
    cmd=[os.path.join(cwd,exe),model,"--tasks",r"..\tasks_long.txt","--ctx","16384","--max-new","60","--kv","rk4v4-e8","--no-cuda-graph"]
    p=subprocess.run(cmd,capture_output=True,text=True,encoding="utf-8",errors="replace",env=env,cwd=cwd,timeout=600)
    ms=[float(l.split("ms=")[1]) for l in p.stderr.splitlines() if l.startswith("[step-t]")]
    print(exe,name,"n",len(ms),"med",round(statistics.median(ms),2) if ms else None,flush=True)
