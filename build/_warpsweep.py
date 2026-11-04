import subprocess, os, statistics, json
root=r"D:\ninfer-hip-migrate"
cwd=os.path.join(root,"build")
model=r"E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer"
rel="ops/linear/gguf/ggml_vec_iq3_s.cu"
base=dict(os.environ)
base["PATH"]=r"C:\Program Files\AMD\ROCm\7.2\bin;"+base["PATH"]
res={}
def run(exe_env_extra, tag):
    env=dict(base); env.update(exe_env_extra); env["NINFER_STEP_T"]="1"
    cmd=[os.path.join(cwd,"infer_mini_nordc.exe"),model,"--tasks",r"..\tasks_long.txt","--ctx","16384","--max-new","60","--kv","rk4v4-e8"]
    p=subprocess.run(cmd,capture_output=True,text=True,encoding="utf-8",errors="replace",env=env,cwd=cwd,timeout=600)
    ms=[float(l.split("ms=")[1]) for l in p.stderr.splitlines() if l.startswith("[step-t]")]
    med=round(statistics.median(ms),2) if ms else None
    print(tag,"n",len(ms),"med",med,flush=True)
    return med
for w in [8,4,6,10,12,16]:
    env=dict(base); env["NINFER_EXTRA_DEFS"]="-DNINFER_VEC_WARPS=%d -DNINFER_VEC_DEBUG_OFF"%w
    p=subprocess.run(["python",r"probe_rebuilt\compile_one.py",rel],capture_output=True,text=True,env=env,cwd=root)
    ok = p.returncode==0
    subprocess.run(["python",r"probe_rebuilt\swap_lib.py",rel],capture_output=True,text=True,env=env,cwd=root)
    env2=dict(env); env2["NINFER_NORDC"]="1"
    subprocess.run(["python",r"probe_rebuilt\link_exe.py"],capture_output=True,text=True,env=env2,cwd=root)
    res[w]=run({}, "warps=%d ok=%s"%(w,ok))
json.dump(res,open(os.path.join(cwd,"_warpsweep.json"),"w"),indent=1)
# restore default 8
env=dict(base); env["NINFER_EXTRA_DEFS"]="-DNINFER_VEC_DEBUG_OFF"
subprocess.run(["python",r"probe_rebuilt\compile_one.py",rel],capture_output=True,text=True,env=env,cwd=root)
subprocess.run(["python",r"probe_rebuilt\swap_lib.py",rel],capture_output=True,text=True,env=env,cwd=root)
env2=dict(env); env2["NINFER_NORDC"]="1"
subprocess.run(["python",r"probe_rebuilt\link_exe.py"],capture_output=True,text=True,env=env2,cwd=root)
print("RESTORED", json.dumps(res))
