
import os, subprocess, time
ROOT=r"D:\ninfer-hip-migrate"; BIN=os.path.join(ROOT,"build")
env=dict(os.environ); env["PATH"]="C:\\Program Files\\AMD\\ROCm\\7.2\\bin;"+env["PATH"]
model=r"E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer"
def run(exe,n):
    t=time.time()
    p=subprocess.run([exe,model,"--tasks",os.path.join(ROOT,"tasks_long.txt"),"--ctx","16384","--max-new",str(n),"--kv","rk4v4-e8"],
                     capture_output=True,text=True,env=env,cwd=BIN,errors="replace")
    w=time.time()-t
    end=[l for l in p.stdout.splitlines() if l.startswith("===END")]
    gen=int(end[-1].split("gen=")[1].split()[0]) if end else -1
    pre=float(end[-1].split("prefill=")[1].split()[0]) if end else 0.0
    return w,gen,pre
for rep in (1,2,3):
    row=[]
    for tag in ("old6","infer_mini_nordc"):
        w,gen,pre=run(os.path.join(BIN,tag+".exe"),1)
        row.append("%s load=%.2f (pre=%.1f gen=%d)"%(tag,w,pre,gen))
    print("rep%d  %s"%(rep,"  |  ".join(row)),flush=True)
