
import os, subprocess, sys, shutil, statistics, time, glob
ROOT=r"D:\ninfer-hip-migrate"; BIN=os.path.join(ROOT,"build"); PY=sys.executable
env=dict(os.environ); env["PATH"]="C:\\Program Files\\AMD\\ROCm\\7.2\\bin;"+env["PATH"]
tus=sorted(os.path.relpath(p, os.path.join(ROOT,"ninfer","src")) for p in glob.glob(os.path.join(ROOT,"ninfer","src","ops","linear","gguf","ggml_vec_*.cu")))
def build(defs, exe_out):
    e2=dict(env)
    if defs: e2["NINFER_EXTRA_DEFS"]=defs
    t=time.time(); bad=0
    for tu in tus:
        r=subprocess.run([PY, os.path.join(ROOT,"probe_rebuilt","compile_one.py"), tu],capture_output=True,text=True,env=e2)
        if r.returncode: print("FAIL",tu,r.stderr[-300:],flush=True); bad+=1; continue
        r=subprocess.run([PY, os.path.join(ROOT,"probe_rebuilt","swap_lib.py"), tu],capture_output=True,text=True,env=env)
        if r.returncode: print("swapFAIL",tu,r.stdout[-200:],flush=True); bad+=1
    print("built %d TUs in %.0fs bad=%d"%(len(tus),time.time()-t,bad),flush=True)
    r=subprocess.run([PY, os.path.join(ROOT,"probe_rebuilt","link_exe.py")],capture_output=True,text=True,env=dict(env,NINFER_NORDC="1"))
    print("link rc",r.returncode,(r.stdout or "")[-80:],flush=True)
    if exe_out: shutil.copyfile(os.path.join(BIN,"infer_mini_nordc.exe"), exe_out)
def run(exe_):
    ev=dict(env); ev["NINFER_STEP_T"]="1"
    p=subprocess.run([exe_,os.path.join(ROOT,"tasks_long.txt"),r"E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer",
                      "--tasks",os.path.join(ROOT,"tasks_long.txt"),"--ctx","16384","--max-new","600","--kv","rk4v4-e8"],
                     capture_output=True,text=True,env=ev,cwd=BIN,errors="replace")
    ms=[float(l.split("ms=")[1]) for l in p.stderr.splitlines() if l.startswith("[step-t]")]
    end=[l for l in p.stdout.splitlines() if l.startswith("===END")]
    return (statistics.median(ms) if len(ms)>50 else None), (end[-1][-50:] if end else "NOEND")
build("-DNINFER_VEC_DEBUG_OFF -DNINFER_VEC_WARPS=4", os.path.join(BIN,"_all_w4.exe"))
vals=[]
for i in range(2):
    med,tail=run(os.path.join(BIN,"infer_mini_nordc.exe")); print("allw4 med=",med,tail,flush=True)
    if med: vals.append(med)
print("ALLW4 MEDIAN", statistics.median(vals) if vals else "NA", flush=True)
