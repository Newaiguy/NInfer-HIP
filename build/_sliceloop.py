
import os, subprocess, sys, statistics, json
ROOT=r"D:\ninfer-hip-migrate"; PY=sys.executable
env=dict(os.environ); env["PATH"]="C:\\Program Files\\AMD\\ROCm\\7.2\\bin;"+env["PATH"]
TUS=["ops\\linear\\gguf\\ggml_vec_%s.cu"%t for t in ["iq1_m","iq1_s","iq2_s","iq2_xs","iq2_xxs","iq3_s","iq3_xxs","iq4_nl","iq4_xs","q2_k","q3_k","q4_k","q5_k","q6_k","q8_0"]]
e2=dict(env); e2["NINFER_EXTRA_DEFS"]="-DNINFER_SLICE_LOOP -DNINFER_VEC_DEBUG_OFF"
for tu in TUS:
    r=subprocess.run([PY,os.path.join(ROOT,"probe_rebuilt","compile_one.py"),tu],capture_output=True,text=True,env=e2)
    if r.returncode: print("FAIL",tu,(r.stderr or "")[-250:],flush=True); sys.exit(1)
    r=subprocess.run([PY,os.path.join(ROOT,"probe_rebuilt","swap_lib.py"),tu],capture_output=True,text=True,env=env)
    if r.returncode: print("SWAPFAIL",tu,(r.stdout or "")[-200:],flush=True); sys.exit(1)
    print("ok",tu.split("\\")[-1],flush=True)
r=subprocess.run([PY,os.path.join(ROOT,"probe_rebuilt","link_exe.py")],capture_output=True,text=True,env=dict(env,NINFER_NORDC="1"))
print("link rc",r.returncode,flush=True)
BIN=os.path.join(ROOT,"build"); model=r"E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer"
em=dict(env); em["NINFER_STEP_T"]="1"
for tag,tasks in (("1k","tasks_long.txt"),("8k","tasks_cp8km.txt")):
    med=[]
    for i in range(2):
        p=subprocess.run([os.path.join(BIN,"infer_mini_nordc.exe"),model,"--tasks",os.path.join(ROOT,tasks),
                          "--ctx","16384","--max-new","60","--kv","rk4v4-e8"],capture_output=True,text=True,env=em,cwd=BIN,errors="replace")
        ms=[float(l.split("ms=")[1]) for l in p.stderr.splitlines() if l.startswith("[step-t]")]
        if ms: med.append(statistics.median(ms))
        print(tag,"run%d median=%.3f n=%d"%(i,med[-1] if ms else -1,len(ms)),flush=True)
    print(tag,"MEDIAN",["%.3f"%x for x in med],flush=True)
