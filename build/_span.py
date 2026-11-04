
import os, subprocess, time
ROOT=r"D:\ninfer-hip-migrate"; BIN=os.path.join(ROOT,"build")
env=dict(os.environ); env["PATH"]="C:\\Program Files\\AMD\\ROCm\\7.2\\bin;"+env["PATH"]; env["NINFER_STEP_T"]="1"
model=r"E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer"
def run(exe,n):
    t=time.time()
    p=subprocess.run([exe,model,"--tasks",os.path.join(ROOT,"tasks_long.txt"),"--ctx","16384","--max-new",str(n),"--kv","rk4v4-e8"],
                     capture_output=True,text=True,env=env,cwd=BIN,errors="replace")
    w=time.time()-t
    end=[l for l in p.stdout.splitlines() if l.startswith("===END")]
    gen=int(end[-1].split("gen=")[1].split()[0]) if end else -1
    ms=[float(l.split("ms=")[1]) for l in p.stderr.splitlines() if l.startswith("[step-t]")]
    return w,gen,(sum(ms)/1000.0 if ms else 0.0),len(ms)
for rep in (1,2,3):
    for tag in ("old6","infer_mini_nordc"):
        exe=os.path.join(BIN,tag+".exe")
        w1,_,_,_=run(exe,1)
        w2,g2,s2,c2=run(exe,1091)
        span=w2-w1
        print("rep%d %-18s w1=%.2f w2=%.2f span=%.2f sum=%.2f steps=%d  real_ms=%.3f  real_tps=%.2f  inflate=%.2f"%(
              rep,tag,w1,w2,span,s2,c2,1000*span/max(c2,1),c2/span if span else 0,span-s2),flush=True)
