
import os, subprocess, sys, shutil, statistics, time
ROOT=r"D:\ninfer-hip-migrate"; BIN=os.path.join(ROOT,"build")
PY=sys.executable
env=dict(os.environ); env["PATH"]="C:\\Program Files\\AMD\\ROCm\\7.2\\bin;"+env["PATH"]
tu="ops\\linear\\gguf\\ggml_vec_q6_k.cu"
shutil.copyfile(os.path.join(BIN,"infer_mini_nordc.exe"), os.path.join(BIN,"_base_w8.exe"))
e2=dict(env); e2["NINFER_EXTRA_DEFS"]="-DNINFER_VEC_DEBUG_OFF -DNINFER_VEC_WARPS=4"
for cmd,ev in [([PY, os.path.join(ROOT,"probe_rebuilt","compile_one.py"), tu], e2),
               ([PY, os.path.join(ROOT,"probe_rebuilt","swap_lib.py"), tu], env),
               ([PY, os.path.join(ROOT,"probe_rebuilt","link_exe.py")], dict(env, NINFER_NORDC="1"))]:
    t=time.time(); r=subprocess.run(cmd,capture_output=True,text=True,env=ev)
    print(cmd[-1][-30:], "rc=",r.returncode, "%.0fs"%(time.time()-t), (r.stdout or "")[-200:].replace("\n"," | "), flush=True)
    if r.returncode: print(r.stderr[-800:]); sys.exit(1)
exe=os.path.join(BIN,"infer_mini_nordc.exe")
print("exe", os.path.getsize(exe), flush=True)
m=os.path.join(ROOT,"tasks_long.txt"); model=r"E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer"
def run(exe_):
    ev=dict(env); ev["NINFER_STEP_T"]="1"
    p=subprocess.run([exe_,model,"--tasks",m,"--ctx","16384","--max-new","600","--kv","rk4v4-e8"],
                     capture_output=True,text=True,env=ev,cwd=BIN,errors="replace")
    ms=[float(l.split("ms=")[1]) for l in p.stderr.splitlines() if l.startswith("[step-t]")]
    end=[l for l in p.stdout.splitlines() if l.startswith("===END")]
    return statistics.median(ms) if len(ms)>50 else None, (end[-1][-55:] if end else "NOEND")
vals=[]
for i in range(2):
    med,tail=run(exe); print("q6w4 med=",med,tail,flush=True)
    if med: vals.append(med)
print("MEDIAN %.3f"%statistics.median(vals) if vals else "NA")
