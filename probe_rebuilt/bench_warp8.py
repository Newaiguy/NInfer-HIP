import os, subprocess, re, sys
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
LOG=os.path.join(ROOT,"build","warp8_results.txt")
def w(s):
    open(LOG,"a",encoding="utf8").write(s+"\n"); print(s, flush=True)
open(LOG,"w").close()

def run(ctx, tasks, label, extra=None):
    env=dict(ENV); env.update(extra or {})
    cmd=[EXE,MODEL,"--ctx",str(ctx),"--max-new","20","--kv","int8","--temp","0.9","--seed","7"]
    if tasks: cmd += ["--tasks",tasks]
    else: cmd += ["The capital of France is",]
    try:
        p=subprocess.run(cmd,capture_output=True,text=True,errors="replace",env=env,timeout=1800)
    except subprocess.TimeoutExpired:
        w("%-14s TIMEOUT"%label); subprocess.run("taskkill /F /IM ninfer_mini_nordc.exe",shell=True); return None
    o=(p.stdout or "")+(p.stderr or "")
    m=re.search(r"prompt=(\d+) gen=(\d+) prefill=([0-9.]+) decode=([0-9.]+)",o)
    if not m:
        tail=[l for l in o.splitlines() if l.strip()][-2:]
        w("%-14s NO MATCH %s"%(label," | ".join(t[:120] for t in tail))); return None
    d=float(m.group(4))
    w("%-14s prompt=%-6s gen=%-3s prefill=%8.2f decode=%7.2f  %6.2f ms/step"%(label,m.group(1),m.group(2),float(m.group(3)),d,1000.0/d))
    return o

w("=== 8 warps / 256 threads, QR=6 group ===")
run(512, None, "ctx512")
run(16384, os.path.join(ROOT,"tasks_doc8k.txt"), "8K")
run(49152, os.path.join(ROOT,"tasks_long.txt"), "31K")
