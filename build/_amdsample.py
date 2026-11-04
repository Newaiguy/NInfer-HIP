
import subprocess, os
cwd=r"D:\ninfer-hip-migrate\build"
model=r"E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer"
env=dict(os.environ); env["PATH"]=r"C:\Program Files\AMD\ROCm\7.2\bin;"+env["PATH"]; env["AMD_LOG_LEVEL"]="3"
p=subprocess.run([os.path.join(cwd,"infer_mini_nordc.exe"),model,"--tasks",r"..\tasks_long.txt","--ctx","16384","--max-new","2","--kv","rk4v4-e8"],
                 capture_output=True,text=True,encoding="utf-8",errors="replace",env=env,cwd=cwd,timeout=600)
ls=[l for l in p.stderr.splitlines() if "aunch" in l]
print("lines with Launch:",len(ls))
for l in ls[:12]: print(repr(l[:220]))
