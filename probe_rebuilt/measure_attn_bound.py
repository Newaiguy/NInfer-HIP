import os, subprocess, re, sys, time
ROOT=r"D:\ninfer-hip-migrate"; OUT=os.path.join(ROOT,"build_nordc")
ROCM_BIN=r"C:\Program Files\AMD\ROCm\7.2\bin"
VCVARS=r"E:\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
LOG=os.path.join(ROOT,"build","attn_bound_results.txt")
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
TASKS=os.path.join(ROOT,"tasks_long.txt")
def w(s):
    with open(LOG,"a",encoding="utf8") as f: f.write(s+"\n")
    print(s, flush=True)
def run(label, extra, kv="int8", gen=20):
    env=dict(ENV); env.update(extra)
    cmd=[EXE,MODEL,"--tasks",TASKS,"--ctx","49152","--max-new",str(gen),"--kv",kv,"--temp","0.9","--seed","7"]
    p=subprocess.run(cmd,capture_output=True,text=True,errors="replace",env=env,timeout=3600)
    out=(p.stdout or "")+"\n"+(p.stderr or "")
    m=re.search(r"prompt=(\d+) gen=(\d+) prefill=([0-9.]+) decode=([0-9.]+)", out)
    if not m:
        tail=[l for l in out.splitlines() if l.strip()][-3:]
        w("%-38s NO MATCH | %s" % (label," || ".join(t[:120] for t in tail))); return None
    dc=float(m.group(4))
    w("%-38s prompt=%s decode=%7.2f t/s  %7.2f ms/step" % (label,m.group(1),dc,1000.0/dc if dc>0 else 0))
    return dc
open(LOG,"w",encoding="utf8").close()
w("=== attn bound test %s ===" % time.strftime("%Y-%m-%d %H:%M:%S"))
i8=run("int8 KV (baseline)", {})
bf=run("bf16 KV (2x traffic)", {}, kv="bf16")
s4=run("splits=4 (48 CTA)", {"NINFER_SIMT_SPLITS":"4"})
s8=run("splits=8 (96 CTA)", {"NINFER_SIMT_SPLITS":"8"})
s16=run("splits=16 (192 CTA)", {})
w("")
if i8 and bf: w("bf16-int8 = %+.2f ms  (big => bandwidth-bound)" % (1000.0/bf - 1000.0/i8))
base=1000.0/s16 if s16 else 0
for nm,v in [("splits8",s8),("splits4",s4)]:
    if v and base: w("%s vs splits16 = %+.2f ms  (big => parallelism-bound)" % (nm, 1000.0/v - base))
w("DONE")
