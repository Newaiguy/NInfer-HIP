
import os, subprocess, sys
ROOT=r"D:\ninfer-hip-migrate"; PY=sys.executable
env=dict(os.environ); env["PATH"]="C:\\Program Files\\AMD\\ROCm\\7.2\\bin;"+env["PATH"]
TUS=["ops\\linear\\gguf\\ggml_vec_%s.cu"%t for t in ["iq1_m","iq1_s","iq2_s","iq2_xs","iq2_xxs","iq3_s","iq3_xxs","iq4_nl","iq4_xs","q2_k","q3_k","q4_k","q5_k","q6_k","q8_0"]]
e2=dict(env); e2["NINFER_EXTRA_DEFS"]="-DNINFER_VEC_DEBUG_OFF"
for tu in TUS:
    r=subprocess.run([PY,os.path.join(ROOT,"probe_rebuilt","compile_one.py"),tu],capture_output=True,text=True,env=e2)
    if r.returncode: print("FAIL",tu,(r.stderr or "")[-250:],flush=True); sys.exit(1)
    subprocess.run([PY,os.path.join(ROOT,"probe_rebuilt","swap_lib.py"),tu],capture_output=True,text=True,env=env)
print("rebuilt 15 TUs (debug off)",flush=True)
r=subprocess.run([PY,os.path.join(ROOT,"probe_rebuilt","link_exe.py")],capture_output=True,text=True,env=dict(env,NINFER_NORDC="1"))
print("link rc",r.returncode,flush=True)
print((r.stdout or "")[-400:],(r.stderr or "")[-400:],flush=True)
if r.returncode==0 and os.path.exists(os.path.join(ROOT,"build","infer_mini_nordc.exe")):
    print("exe bytes",os.path.getsize(os.path.join(ROOT,"build","infer_mini_nordc.exe")),flush=True)
    for arm in ("8k","mtp","96k"):
        g=subprocess.run([PY,os.path.join(ROOT,"build","_gate.py"),"--arms",arm],capture_output=True,text=True,env=env,cwd=ROOT)
        print("=== ARM",arm,"rc",g.returncode,flush=True)
        print((g.stdout or "")[-800:],flush=True)
