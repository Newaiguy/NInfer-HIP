import subprocess, os, re
root=r"D:\ninfer-hip-migrate"; cwd=os.path.join(root,"build")
model=r"E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer"
base=dict(os.environ); base["PATH"]=r"C:\Program Files\AMD\ROCm\7.2\bin;"+base["PATH"]; base["AMD_LOG_LEVEL"]="3"
def count(exe,extra):
    cmd=[os.path.join(cwd,exe),model,"--tasks",r"..\tasks_long.txt","--ctx","16384","--max-new","5","--kv","rk4v4-e8"]+extra
    p=subprocess.run(cmd,capture_output=True,text=True,encoding="utf-8",errors="replace",env=base,cwd=cwd,timeout=900)
    return len(p.stderr.splitlines())
for exe in ("old6.exe","infer_mini_nordc.exe"):
    a=count(exe,[]); b=count(exe,["--max-new","25"]) if False else None
    print(exe,"loglines(maxnew5)=",a,flush=True)
