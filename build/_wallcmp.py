
import subprocess, os, statistics, time
root=r"D:\ninfer-hip-migrate"; cwd=os.path.join(root,"build")
env=dict(os.environ); env["PATH"]=r"C:\Program Files\AMD\ROCm\7.2\bin;"+env["PATH"]
def run(cmd,e=None,cwd_=root):
    p=subprocess.run(cmd,capture_output=True,text=True,cwd=cwd_,env=e or env,errors="replace")
    return p
# restore pristine sources
run(["git","checkout","--","ninfer/src/models/qwen3_5/program/decode.cpp",
     "ninfer/src/ops/softmax_attention/dense/causal_cache/causal_softmax_attention.cpp"])
for f in [r"models\qwen3_5\program\decode.cpp", r"ops\softmax_attention\dense\causal_cache\causal_softmax_attention.cpp"]:
    p=run(["python",r"probe_rebuilt\compile_one.py",f]); assert p.returncode==0, p.stderr[-500:]
    p=run(["python",r"probe_rebuilt\swap_lib.py",f]); assert p.returncode==0, p.stderr[-500:]
p=run(["python",r"probe_rebuilt\link_exe.py"],dict(env,**{"NINFER_NORDC":"1"})); assert p.returncode==0, p.stderr[-500:]
exes={"old6":os.path.join(cwd,"old6.exe"),"cur":os.path.join(cwd,"infer_mini_nordc.exe")}
model=r"E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer"
e=dict(env); e["NINFER_STEP_T"]="1"
for tag,exe in exes.items():
    cmd=[exe,model,"--tasks",r"..\tasks_long.txt","--ctx","16384","--max-new","600","--kv","rk4v4-e8"]
    t0=time.time(); p=subprocess.run(cmd,capture_output=True,text=True,env=e,cwd=cwd,errors="replace"); wall=time.time()-t0
    ms=[float(l.split("ms=")[1]) for l in p.stderr.splitlines() if l.startswith("[step-t]")]
    end=[l for l in p.stdout.splitlines() if l.startswith("===END")]
    print(tag,"wall=%.2f"%wall,"steps=%d"%len(ms),"sum_ms=%.1f"%sum(ms) if ms else "-",
          "median=%.2f"%statistics.median(ms) if ms else "-","|",end[-1] if end else "NOEND")
