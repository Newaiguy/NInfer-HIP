import os, subprocess, re
ROOT=r"D:\ninfer-hip-migrate"; OUT=os.path.join(ROOT,"build_nordc")
ROCM_BIN=r"C:\Program Files\AMD\ROCm\7.2\bin"
VCVARS=r"E:\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
bat=os.path.join(OUT,"_env.bat")
with open(bat,"w",newline="\r\n") as f:
    f.write(f'@echo off\ncall "{VCVARS}" >nul 2>&1\nset PATH=%PATH%;{ROCM_BIN}\nset\n')
r=subprocess.run(["cmd","/c",bat],capture_output=True,text=True,errors="replace")
ENV={}
for line in r.stdout.splitlines():
    if "=" in line:
        k,v=line.split("=",1); ENV[k.upper()]=v
EXE=os.path.join(ROOT,"build","ninfer_mini_nordc.exe")
MODEL=r"E:\ninfer-models\qwen3_8_27b_gsq_iq3s.ninfer"
PROMPT="Write a short paragraph explaining why the sky is blue, then list three facts about the Moon."
for kv in ["bf16","int8","fp16"]:
    p=subprocess.run([EXE,MODEL,PROMPT,"--ctx","1024","--max-new","40","--kv",kv,"--temp","0","--seed","1"],capture_output=True,text=True,errors="replace",env=ENV,timeout=900)
    out=(p.stdout or "")
    m=re.search(r"decode=([0-9.]+)",p.stderr or "")
    txt=out.strip().replace("\n"," ")[:230]
    print("=== kv=%s rc=%d decode=%s" % (kv,p.returncode, m.group(1) if m else "?"))
    print(txt)
    print()
