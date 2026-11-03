import os, subprocess
ROOT=r"D:\ninfer-hip-migrate"; OUT=os.path.join(ROOT,"build_nordc")
ROCM_BIN=r"C:\Program Files\AMD\ROCm\7.2\bin"
VCVARS=r"E:\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
bat=os.path.join(OUT,"_env.bat")
with open(bat,"w",newline="\r\n") as f:
    f.write(f'@echo off\ncall "{VCVARS}" >nul 2>&1\nset PATH=%PATH%;{ROCM_BIN}\nset\n')
r=subprocess.run(["cmd","/c",bat],capture_output=True,text=True,errors="replace")
BASE={}
for line in r.stdout.splitlines():
    if "=" in line:
        k,v=line.split("=",1); BASE[k.upper()]=v
EXE=os.path.join(ROOT,"build","ninfer_mini_nordc.exe")
MODEL=r"E:\ninfer-models\qwen3_8_27b_gsq_iq3s.ninfer"
for label,args in [
  ("plain", ["Hello","--ctx","512","--max-new","16","--kv","int8"]),
  ("temp",  ["Hello","--ctx","512","--max-new","16","--kv","int8","--temp","0.9"]),
  ("topk",  ["Hello","--ctx","512","--max-new","16","--kv","int8","--top-k","40"]),
  ("seed",  ["Hello","--ctx","512","--max-new","16","--kv","int8","--seed","7"]),
]:
    p=subprocess.run([EXE,MODEL]+args,capture_output=True,text=True,errors="replace",env=BASE,timeout=1200)
    out=(p.stdout or "")+(p.stderr or "")
    tail=[l for l in out.splitlines() if l.strip()][-3:]
    print(label, "rc=",p.returncode, "|", " || ".join(t[:150] for t in tail), flush=True)
