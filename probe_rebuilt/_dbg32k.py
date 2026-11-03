import os,subprocess
ROOT=r"D:\ninfer-hip-migrate"; OUT=os.path.join(ROOT,"build_nordc")
ROCM_BIN=r"C:\Program Files\AMD\ROCm\7.2\bin"
VCVARS=r"E:\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
bat=os.path.join(OUT,"_env.bat")
with open(bat,"w",newline="\r\n") as f:
    f.write(f'@echo off\ncall "{VCVARS}" >nul 2>&1\nset PATH=%PATH%;{ROCM_BIN}\nset\n')
r=subprocess.run(["cmd","/c",bat],capture_output=True,text=True,errors="replace")
env={}
for line in r.stdout.splitlines():
    if "=" in line:
        k,v=line.split("=",1); env[k.upper()]=v
env["NINFER_ATTN_SIMT"]="1"
exe=os.path.join(ROOT,"build","ninfer_mini_nordc.exe")
ids=os.path.join(ROOT,"ids_32768.txt")
cmd=[exe,r"E:\ninfer-models\qwen3_8_27b_gsq_iq3s.ninfer","--ids",ids,"--ctx","32768","--max-new","12","--kv","int8"]
p=subprocess.run(cmd,capture_output=True,text=True,errors="replace",env=env,timeout=3000)
print("rc=",p.returncode)
print("--- stdout ---")
print((p.stdout or "")[-1500:])
print("--- stderr ---")
print((p.stderr or "")[-2500:])
