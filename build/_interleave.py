import subprocess, os, statistics
cwd=r"D:\ninfer-hip-migrate\build"
model=r"E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer"
base=dict(os.environ); base["PATH"]=r"C:\Program Files\AMD\ROCm\7.2\bin;"+base["PATH"]; base["NINFER_STEP_T"]="1"
res={"old6.exe":[],"infer_mini_nordc.exe":[]}
for rep in range(5):
    for exe in ["old6.exe","infer_mini_nordc.exe"]:
        cmd=[os.path.join(cwd,exe),model,"--tasks",r"..\tasks_long.txt","--ctx","16384","--max-new","60","--kv","rk4v4-e8"]
        p=subprocess.run(cmd,capture_output=True,text=True,encoding="utf-8",errors="replace",env=base,cwd=cwd,timeout=600)
        ms=[float(l.split("ms=")[1]) for l in p.stderr.splitlines() if l.startswith("[step-t]")]
        if ms: res[exe].append(statistics.median(ms))
    print("rep",rep,{k:[round(v,2) for v in vs] for k,vs in res.items()},flush=True)
for k,vs in res.items():
    if vs: print(k,"median-of-medians",round(statistics.median(vs),2),"spread",round(max(vs)-min(vs),2))
