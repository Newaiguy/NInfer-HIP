
import os, subprocess, statistics, time
ROOT=r"D:\ninfer-hip-migrate"; BIN=os.path.join(ROOT,"build")
env=dict(os.environ); env["PATH"]="C:\\Program Files\\AMD\\ROCm\\7.2\\bin;"+env["PATH"]; env["NINFER_STEP_T"]="1"
model=r"E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer"
# long, non-EOS task: repeat a benign instruction many times so gen ~= max_new
def run(exe, n):
    t=time.time()
    p=subprocess.run([exe,model,"--tasks",os.path.join(ROOT,"tasks_long.txt"),"--ctx","16384","--max-new",str(n),"--kv","rk4v4-e8"],
                     capture_output=True,text=True,env=env,cwd=BIN,errors="replace")
    wall=time.time()-t
    ms=[float(l.split("ms=")[1]) for l in p.stderr.splitlines() if l.startswith("[step-t]")]
    end=[l for l in p.stdout.splitlines() if l.startswith("===END")]
    gen=int(end[-1].split("gen=")[1].split()[0]) if end else -1
    return wall, sum(ms)/1000.0, len(ms), gen, (end[-1][-40:] if end else "NOEND")
for tag in ["old6","infer_mini_nordc"]:
    exe=os.path.join(BIN,tag+".exe")
    for n in (600,600):
        w,s,c,gen,tail=run(exe,n)
        print("%-18s n=%d wall=%.2f sum=%.2f steps=%d gen=%d load=%.2f | %s"%(tag,n,w,s,c,gen,w-s,tail),flush=True)
