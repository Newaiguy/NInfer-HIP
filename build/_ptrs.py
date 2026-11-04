
import subprocess, os
root=r"D:\ninfer-hip-migrate"; cwd=os.path.join(root,"build")
e=dict(os.environ); e["PATH"]="C:\\Program Files\\AMD\\ROCm\\7.2\\bin;"+e["PATH"]
e["NINFER_ALLOC_BW"]="1"
model=r"E:\\ninfer-models\\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer"
for tag in ["old6","cur"]:
    exe=os.path.join(cwd,"old6.exe" if tag=="old6" else "infer_mini_nordc.exe")
    cmd=[exe,model,"--tasks",r"..\tasks_long.txt","--ctx","16384","--max-new","4","--kv","rk4v4-e8"]
    p=subprocess.run(cmd,capture_output=True,text=True,env=e,cwd=cwd,errors="replace")
    print("=== "+tag)
    for l in p.stdout.splitlines()+p.stderr.splitlines():
        if "[alloc-bw]" in l: print("  ",l.strip())
