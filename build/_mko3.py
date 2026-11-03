import os
src=open(r"D:\ninfer-hip-migrate\build\_restore6.bat",encoding="utf-8",errors="ignore").read().splitlines()
out=[]
for ln in src:
    if ln.startswith("set NINFER_EXTRA_DEFS"):
        out.append("set NINFER_EXTRA_DEFS=-DNINFER_VEC_DEBUG_OFF -O3")
    else:
        out.append(ln)
out[-1:-1]=["echo ===O3ALL 96K===",
 "set PYTHONIOENCODING=utf-8",
 "python probe_rebuilt\\run_capture.py build\\infer_mini_nordc.exe E:\\ninfer-models\\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer --tasks tasks_fw96k.txt --ctx 98304 --max-new 16 --kv rk4v4-e8",
 "echo DONE_O3ALL"]
open(r"D:\ninfer-hip-migrate\build\_o3all.bat","w",newline="\r\n").write("\n".join(out))
print(len(out),"lines")