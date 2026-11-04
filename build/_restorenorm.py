
import os, subprocess, sys
ROOT=r"D:\ninfer-hip-migrate"; PY=sys.executable
env=dict(os.environ); env["PATH"]="C:\\Program Files\\AMD\\ROCm\\7.2\\bin;"+env["PATH"]
TUS=[r"ops\launcher\rmsnorm.cu", r"ops\rmsnorm_rope\launch.cu", r"ops\launcher\rmsnorm_pack_tail.cu"]
for tu in TUS:
    r=subprocess.run([PY,os.path.join(ROOT,"probe_rebuilt","compile_one.py"),tu],capture_output=True,text=True,env=env)
    if r.returncode: print("FAIL",tu,(r.stderr or "")[-200:],flush=True); sys.exit(1)
    subprocess.run([PY,os.path.join(ROOT,"probe_rebuilt","swap_lib.py"),tu],capture_output=True,text=True,env=env)
r=subprocess.run([PY,os.path.join(ROOT,"probe_rebuilt","link_exe.py")],capture_output=True,text=True,env=dict(env,NINFER_NORDC="1"))
print("restored rc",r.returncode,"exe",os.path.getsize(os.path.join(ROOT,"build","infer_mini_nordc.exe")),flush=True)
