
import os, subprocess, sys, statistics
ROOT=r"D:\ninfer-hip-migrate"; PY=sys.executable
env=dict(os.environ); env["PATH"]="C:\\Program Files\\AMD\\ROCm\\7.2\\bin;"+env["PATH"]
TUS=[r"ops\launcher\rmsnorm.cu", r"ops\rmsnorm_rope\launch.cu", r"ops\launcher\rmsnorm_pack_tail.cu"]
e2=dict(env); e2["NINFER_EXTRA_DEFS"]="-O3"
for tu in TUS:
    r=subprocess.run([PY,os.path.join(ROOT,"probe_rebuilt","compile_one.py"),tu],capture_output=True,text=True,env=e2)
    if r.returncode: print("FAIL",tu,(r.stderr or "")[-300:],flush=True); sys.exit(1)
    r=subprocess.run([PY,os.path.join(ROOT,"probe_rebuilt","swap_lib.py"),tu],capture_output=True,text=True,env=env)
    if r.returncode: print("SWAPFAIL",tu,(r.stdout or "")[-200:],flush=True); sys.exit(1)
print("compiled 3 TUs with -O3",flush=True)
r=subprocess.run([PY,os.path.join(ROOT,"probe_rebuilt","link_exe.py")],capture_output=True,text=True,env=dict(env,NINFER_NORDC="1"))
print("link rc",r.returncode,flush=True)
BIN=os.path.join(ROOT,"build"); model=r"E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer"
em=dict(env); em["NINFER_STEP_T"]="1"
med=[]
for i in range(2):
    p=subprocess.run([os.path.join(BIN,"infer_mini_nordc.exe"),model,"--tasks",os.path.join(ROOT,"tasks_long.txt"),"--ctx","16384","--max-new","60","--kv","rk4v4-e8"],
                     capture_output=True,text=True,env=em,cwd=BIN,errors="replace")
    ms=[float(l.split("ms=")[1]) for l in p.stderr.splitlines() if l.startswith("[step-t]")]
    if ms: med.append(statistics.median(ms))
    print("run%d median=%.3f n=%d"%(i,med[-1] if ms else -1,len(ms)),flush=True)
print("O3-rmsnorm median:",["%.3f"%x for x in med],flush=True)
