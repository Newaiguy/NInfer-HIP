
import subprocess, os, re
root=r"D:\ninfer-hip-migrate"; cwd=os.path.join(root,"build")
e=dict(os.environ); e["PATH"]="C:\\Program Files\\AMD\\ROCm\\7.2\\bin;"+e["PATH"]
e["AMD_LOG_LEVEL"]="3"
model=r"E:\\ninfer-models\\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer"
exe=os.path.join(cwd,"old6.exe")
cmd=[exe,model,"--tasks",r"..\tasks_one.txt","--ctx","16384","--max-new","4","--kv","rk4v4-e8"]
p=subprocess.run(cmd,capture_output=True,text=True,env=e,cwd=cwd,errors="replace")
lines=[l for l in (p.stdout+p.stderr).splitlines() if "hipModuleLaunchKernel" in l or "LaunchKernel" in l]
print("launch lines:",len(lines))
for l in lines[:6]: print("  ",l[:260])
