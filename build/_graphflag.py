import subprocess, os
root=r"D:\ninfer-hip-migrate"; cwd=os.path.join(root,"build")
model=r"E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer"
base=dict(os.environ); base["PATH"]=r"C:\Program Files\AMD\ROCm\7.2\bin;"+base["PATH"]; base["NINFER_STEP_T"]="1"
for exe in ("old6.exe","infer_mini_nordc.exe"):
    cmd=[os.path.join(cwd,exe),model,"--tasks",r"..\tasks_long.txt","--ctx","16384","--max-new","6","--kv","rk4v4-e8"]
    p=subprocess.run(cmd,capture_output=True,text=True,encoding="utf-8",errors="replace",env=base,cwd=cwd,timeout=900)
    lines=[l for l in p.stderr.splitlines() if l.startswith("[step-t]")]
    print(exe, lines[:4], flush=True)
