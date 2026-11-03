import os, subprocess, re, time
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
MODEL=r"E:\\ninfer-models\qwen3_8_27b_gsq_iq3s.ninfer"
def show(label,p):
    o=(p.stdout or "")+(p.stderr or "")
    m=re.search(r"prompt=(\d+) gen=(\d+) prefill=([0-9.]+) decode=([0-9.]+)",o)
    if not m:
        tail=[l for l in o.splitlines() if l.strip()][-2:]
        print("%-26s NO MATCH %s" % (label," | ".join(t[:100] for t in tail))); return None
    d=float(m.group(4))
    print("%-26s prompt=%-6s decode=%7.2f t/s  %6.2f ms/step" % (label,m.group(1),d,1000.0/d))
    return d
print("=== full-group attention (QR=6) ===")
p=subprocess.run([EXE,MODEL,"The capital of France is","--ctx","512","--max-new","24","--kv","int8","--temp","0","--seed","1"],capture_output=True,text=True,errors="replace",env=ENV,timeout=900)
d512=show("ctx512",p); print("   text:",(p.stdout or "").strip()[:100])
p=subprocess.run([EXE,MODEL,"--tasks",os.path.join(ROOT,"tasks_4k.txt"),"--ctx","16384","--max-new","24","--kv","int8","--temp","0","--seed","1"],capture_output=True,text=True,errors="replace",env=ENV,timeout=1800)
d8k=show("8K (prompt 8195)",p); print("   text:",(p.stdout or "").split("===TASK doc===")[-1].split("===IDS")[0].strip().replace("\n"," ")[:150])
p=subprocess.run([EXE,MODEL,"--tasks",os.path.join(ROOT,"tasks_long.txt"),"--ctx","49152","--max-new","20","--kv","int8","--temp","0.9","--seed","7"],capture_output=True,text=True,errors="replace",env=ENV,timeout=1800)
d31k=show("31K (prompt 31483)",p)
