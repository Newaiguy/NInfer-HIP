
import os, subprocess, time
ROOT=r"D:\ninfer-hip-migrate"; BIN=os.path.join(ROOT,"build")
env=dict(os.environ); env["PATH"]="C:\\Program Files\\AMD\\ROCm\\7.2\\bin;"+env["PATH"]; env["NINFER_STEP_T"]="1"
model=r"E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer"
TASK=os.path.join(ROOT,"tasks_long8k.txt")
def run(exe,n):
    t=time.time()
    p=subprocess.run([exe,model,"--tasks",TASK,"--ctx","16384","--max-new",str(n),"--kv","rk4v4-e8"],
                     capture_output=True,text=True,env=env,cwd=BIN,errors="replace")
    w=time.time()-t
    end=[l for l in p.stdout.splitlines() if l.startswith("===END")]
    gen=int(end[-1].split("gen=")[1].split()[0]) if end else -1
    dec=float(end[-1].split("decode=")[1].split()[0]) if end else 0.0
    return w,gen,dec
exe=os.path.join(BIN,"infer_mini_nordc.exe")
prev=None
for n in (1,150,300,450,600,750):
    w,g,d=run(exe,n)
    print("n=%-4d wall=%.2f gen=%-4d dec_tps=%.2f  stepT_ms=%.2f"%(n,w,g,d,(1000*g/d) if d else 0),flush=True)
