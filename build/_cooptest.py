import subprocess, os, statistics
root=r"D:\ninfer-hip-migrate"; cwd=os.path.join(root,"build")
model=r"E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer"
rel="ops/linear/gguf/ggml_vec_iq3_s.cu"
base=dict(os.environ); base["PATH"]=r"C:\Program Files\AMD\ROCm\7.2\bin;"+base["PATH"]
env=dict(base); env["NINFER_EXTRA_DEFS"]="-DNINFER_VEC_COOP -DNINFER_VEC_DEBUG_OFF"
a=subprocess.run(["python",r"probe_rebuilt\compile_one.py",rel],capture_output=True,text=True,env=env,cwd=root)
print("compile rc",a.returncode,flush=True)
if a.returncode:
    print((a.stdout+a.stderr)[-1500:],flush=True)
else:
    subprocess.run(["python",r"probe_rebuilt\swap_lib.py",rel],capture_output=True,text=True,env=env,cwd=root)
    e2=dict(env); e2["NINFER_NORDC"]="1"
    subprocess.run(["python",r"probe_rebuilt\link_exe.py"],capture_output=True,text=True,env=e2,cwd=root)
    e3=dict(base); e3["NINFER_STEP_T"]="1"
    cmd=[os.path.join(cwd,"infer_mini_nordc.exe"),model,"--tasks",r"..\tasks_long.txt","--ctx","16384","--max-new","60","--kv","rk4v4-e8"]
    p=subprocess.run(cmd,capture_output=True,text=True,encoding="utf-8",errors="replace",env=e3,cwd=cwd,timeout=900)
    ms=[float(l.split("ms=")[1]) for l in p.stderr.splitlines() if l.startswith("[step-t]")]
    txt=[l for l in p.stdout.splitlines() if "===END" in l]
    print("coop n",len(ms),"med",round(statistics.median(ms),3) if ms else None,txt[:1],flush=True)
