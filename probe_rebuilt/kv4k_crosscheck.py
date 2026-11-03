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
tf=os.path.join(ROOT,"tasks_4k.txt")
def run(label,kv,extra):
    env=dict(ENV); env.update(extra)
    p=subprocess.run([EXE,MODEL,"--tasks",tf,"--ctx","16384","--max-new","24","--kv",kv,"--temp","0","--seed","1"],capture_output=True,text=True,errors="replace",env=env,timeout=1800)
    o=(p.stdout or "")
    m=re.search(r"prompt=(\d+) gen=(\d+) prefill=([0-9.]+) decode=([0-9.]+)",o)
    body=o.split("===TASK doc===")[-1].split("===IDS doc===")[0].strip().replace("\n"," ")
    print("=== %-24s rc=%d prompt=%s decode=%s" % (label,p.returncode,m.group(1) if m else "?",m.group(4) if m else "?"))
    print(body[:240]); print()
run("int8 + SIMT on","int8",{})
run("int8 + SIMT off (WMMA)","int8",{"NINFER_ATTN_SIMT":"0"})
run("bf16 + SIMT on","bf16",{})
