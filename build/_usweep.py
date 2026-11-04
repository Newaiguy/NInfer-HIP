
import os, subprocess, sys, statistics
ROOT=r"D:\ninfer-hip-migrate"; PY=sys.executable
env=dict(os.environ); env["PATH"]="C:\\Program Files\\AMD\\ROCm\\7.2\\bin;"+env["PATH"]
TUS=["ops\\linear\\gguf\\ggml_vec_%s.cu"%t for t in ["iq1_m","iq1_s","iq2_s","iq2_xs","iq2_xxs","iq3_s","iq3_xxs","iq4_nl","iq4_xs","q2_k","q3_k","q4_k","q5_k","q6_k","q8_0"]]
BIN=os.path.join(ROOT,"build"); model=r"E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer"
def build(defs):
    e2=dict(env); e2["NINFER_EXTRA_DEFS"]=defs
    for tu in TUS:
        r=subprocess.run([PY,os.path.join(ROOT,"probe_rebuilt","compile_one.py"),tu],capture_output=True,text=True,env=e2)
        if r.returncode: print("COMPILE FAIL",defs,tu,(r.stderr or "")[-300:],flush=True); return False
        subprocess.run([PY,os.path.join(ROOT,"probe_rebuilt","swap_lib.py"),tu],capture_output=True,text=True,env=env)
    r=subprocess.run([PY,os.path.join(ROOT,"probe_rebuilt","link_exe.py")],capture_output=True,text=True,env=dict(env,NINFER_NORDC="1"))
    if r.returncode: print("LINK FAIL",defs,(r.stderr or "")[-300:],flush=True); return False
    return True
def measure(tasks="tasks_long.txt",mn="60",n=2):
    em=dict(env); em["NINFER_STEP_T"]="1"; med=[]
    for i in range(n):
        p=subprocess.run([os.path.join(BIN,"infer_mini_nordc.exe"),model,"--tasks",os.path.join(ROOT,tasks),
                          "--ctx","16384","--max-new",mn,"--kv","rk4v4-e8"],capture_output=True,text=True,env=em,cwd=BIN,errors="replace")
        ms=[float(l.split("ms=")[1]) for l in p.stderr.splitlines() if l.startswith("[step-t]")]
        if ms: med.append(statistics.median(ms))
    return med
for U in ("1","3","4"):
    defs="-DNINFER_VEC_DEBUG_OFF -DNINFER_SLICE_U2=%s"%U
    if not build(defs): sys.exit(1)
    m=measure()
    print("U=%s 1K median %s  exe=%d"%(U,["%.3f"%x for x in m],os.path.getsize(os.path.join(BIN,"infer_mini_nordc.exe"))),flush=True)
print("restoring default U=2",flush=True)
build("-DNINFER_VEC_DEBUG_OFF")
m=measure()
print("U=2(default) 1K median %s exe=%d"%(["%.3f"%x for x in m],os.path.getsize(os.path.join(BIN,"infer_mini_nordc.exe"))),flush=True)
