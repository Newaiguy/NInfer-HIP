
import os, subprocess, time, statistics
ROOT=r"D:\ninfer-hip-migrate"; BIN=os.path.join(ROOT,"build")
env=dict(os.environ); env["PATH"]="C:\\Program Files\\AMD\\ROCm\\7.2\\bin;"+env["PATH"]; env["NINFER_STEP_T"]="1"
model=r"E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer"
def run(exe):
    t=time.time()
    p=subprocess.run([exe,model,"--tasks",os.path.join(ROOT,"tasks_long.txt"),"--ctx","16384","--max-new","3000","--kv","rk4v4-e8"],
                     capture_output=True,text=True,env=env,cwd=BIN,errors="replace")
    wall=time.time()-t
    ms=[float(l.split("ms=")[1]) for l in p.stderr.splitlines() if l.startswith("[step-t]")]
    end=[l for l in p.stdout.splitlines() if l.startswith("===END")]
    gen=int(end[-1].split("gen=")[1].split()[0]) if end else -1
    pre=float(end[-1].split("prefill=")[1].split()[0]) if end else 0.0
    return wall, sum(ms)/1000.0, len(ms), gen, pre
for rep in (1,2):
    for tag in ("old6","infer_mini_nordc"):
        w,s,c,gen,pre=run(os.path.join(BIN,tag+".exe"))
        dec=1000.0*gen/(1000.0*s) if s else 0
        print("rep%d %-18s wall=%.2f sum=%.2f steps=%d gen=%d prefill=%.1f sum_tps=%.2f implied_load=%.2f"%(
              rep,tag,w,s,c,gen,pre,dec,w-pre/1000.0-s),flush=True)
