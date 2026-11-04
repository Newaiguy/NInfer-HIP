import subprocess, os, statistics, json
root=r"D:\ninfer-hip-migrate"; cwd=os.path.join(root,"build")
model=r"E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer"
rel="ops/linear/gguf/ggml_vec_iq3_s.cu"
base=dict(os.environ); base["PATH"]=r"C:\Program Files\AMD\ROCm\7.2\bin;"+base["PATH"]
def build(defs):
    env=dict(base); env["NINFER_EXTRA_DEFS"]=defs
    a=subprocess.run(["python",r"probe_rebuilt\compile_one.py",rel],capture_output=True,text=True,env=env,cwd=root)
    subprocess.run(["python",r"probe_rebuilt\swap_lib.py",rel],capture_output=True,text=True,env=env,cwd=root)
    e2=dict(env); e2["NINFER_NORDC"]="1"
    subprocess.run(["python",r"probe_rebuilt\link_exe.py"],capture_output=True,text=True,env=e2,cwd=root)
    return a.returncode
def run(tag):
    env=dict(base); env["NINFER_STEP_T"]="1"
    cmd=[os.path.join(cwd,"infer_mini_nordc.exe"),model,"--tasks",r"..\tasks_long.txt","--ctx","16384","--max-new","60","--kv","rk4v4-e8"]
    p=subprocess.run(cmd,capture_output=True,text=True,encoding="utf-8",errors="replace",env=env,cwd=cwd,timeout=600)
    ms=[float(l.split("ms=")[1]) for l in p.stderr.splitlines() if l.startswith("[step-t]")]
    print(tag,"n",len(ms),"med",round(statistics.median(ms),2) if ms else None,flush=True)
    return statistics.median(ms) if ms else None
res={}
for tag,defs in [("q8b","-DNINFER_Q8B -DNINFER_VEC_DEBUG_OFF"),("base","-DNINFER_VEC_DEBUG_OFF")]:
    rc=build(defs); res[tag]=run(tag+" rc=%d"%rc)
build("-DNINFER_VEC_DEBUG_OFF")
print("RESTORED",json.dumps(res))
