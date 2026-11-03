import os, subprocess, re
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
IDS=os.path.join(ROOT,"ids_32768.txt")

def run(label, extra, ctx, gen, ids=None, prompt=None):
    env=dict(BASE); env.update(extra)
    cmd=[EXE,MODEL]
    if ids: cmd += ["--ids",ids]
    if prompt: cmd += [prompt]
    cmd += ["--ctx",str(ctx),"--max-new",str(gen),"--kv","int8","--temp","0.9","--seed","7"]
    p=subprocess.run(cmd,capture_output=True,text=True,errors="replace",env=env,timeout=3000)
    out=(p.stdout or "")+"\n"+(p.stderr or "")
    m=re.search(r"decode=([0-9.]+) tok/s", out)
    g=re.search(r"generated=(\d+)", out)
    d=float(m.group(1)) if m else 0.0
    print("%-44s decode=%7.2f t/s  %7.2f ms/step  gen=%s" % (label, d, (1000.0/d if d>0 else 0), g.group(1) if g else "?"), flush=True)
    return d

print("=== ctx 512 ===")
a=run("512 SIMT(default)",{},512,32)
b=run("512 WMMA+SKIP_ATTN",{"NINFER_ATTN_SIMT":"0","NINFER_SKIP_ATTN":"1"},512,32)
c=run("512 WMMA",{"NINFER_ATTN_SIMT":"0"},512,32)
print("=== ctx 32768 ===")
d=run("32K SIMT(default)",{},32768,32,ids=IDS)
e=run("32K WMMA+SKIP_ATTN",{"NINFER_ATTN_SIMT":"0","NINFER_SKIP_ATTN":"1"},32768,32,ids=IDS)
f=run("32K WMMA",{"NINFER_ATTN_SIMT":"0"},32768,32,ids=IDS)
print()
def ms(d): return 1000.0/d if d>0 else None
if ms(a) and ms(b): print("attn@512  SIMT = %6.2f ms" % (ms(a)-ms(b)))
if ms(c) and ms(b): print("attn@512  WMMA = %6.2f ms" % (ms(c)-ms(b)))
if ms(d) and ms(e): print("attn@32K  SIMT = %6.2f ms" % (ms(d)-ms(e)))
if ms(f) and ms(e): print("attn@32K  WMMA = %6.2f ms" % (ms(f)-ms(e)))
if ms(e): print("no-attn floor 32K = %6.2f ms (=%.1f t/s)" % (ms(e), e))