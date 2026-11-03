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
LOG=os.path.join(ROOT,"build","vprefetch_results.txt")
def w(s):
    open(LOG,"a",encoding="utf8").write(s+"\n"); print(s, flush=True)
open(LOG,"w").close()
def run(label, ctx, tasks):
    cmd=[EXE,MODEL,"--ctx",str(ctx),"--max-new","20","--kv","int8","--temp","0.9","--seed","7"]
    cmd += (["--tasks",tasks] if tasks else ["The capital of France is",])
    try:
        p=subprocess.run(cmd,capture_output=True,text=True,errors="replace",env=dict(ENV),timeout=1800)
    except subprocess.TimeoutExpired:
        w("%-12s TIMEOUT"%label); subprocess.run("taskkill /F /IM ninfer_mini_nordc.exe",shell=True); return
    o=(p.stdout or "")+(p.stderr or "")
    m=re.search(r"prompt=(\d+) gen=(\d+) prefill=([0-9.]+) decode=([0-9.]+)",o)
    if not m:
        w("%-12s NOMATCH"%label); return
    w("%-12s prompt=%-6s decode=%7.2f  %6.2f ms/step"%(label,m.group(1),float(m.group(4)),1000.0/float(m.group(4))))
w("=== V prefetch before softmax barrier ===")
run("31K",49152,os.path.join(ROOT,"tasks_long.txt"))
run("31K rep2",49152,os.path.join(ROOT,"tasks_long.txt"))
