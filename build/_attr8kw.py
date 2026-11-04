
import os, subprocess, time
ROOT=r"D:\ninfer-hip-migrate"; BIN=os.path.join(ROOT,"build")
base=dict(os.environ); base["PATH"]="C:\\Program Files\\AMD\\ROCm\\7.2\\bin;"+base["PATH"]
model=r"E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer"
TASK=os.path.join(ROOT,"tasks_long8k.txt")
def run(exe,n,extra):
    env=dict(base); env["NINFER_STEP_T"]="1"; env.update(extra)
    t=time.time()
    p=subprocess.run([exe,model,"--tasks",TASK,"--ctx","16384","--max-new",str(n),"--kv","rk4v4-e8"],
                     capture_output=True,text=True,env=env,cwd=BIN,errors="replace")
    w=time.time()-t
    end=[l for l in p.stdout.splitlines() if l.startswith("===END")]
    gen=int(end[-1].split("gen=")[1].split()[0]) if end else -1
    dec=float(end[-1].split("decode=")[1].split()[0]) if end else 0.0
    ms=[float(l.split("ms=")[1]) for l in p.stderr.splitlines() if l.startswith("[step-t]")]
    return w,gen,dec,(sum(ms)/1000.0 if ms else 0.0),len(ms)
exe=os.path.join(BIN,"infer_mini_nordc.exe")
for tag,extra in (("base",{}),("skipATTN",{"NINFER_SKIP_ATTN":"1"}),("skipSIMT",{"NINFER_SKIP_ATTN_SIMT":"1"}),("skipGEMV",{"NINFER_SKIP_GEMV":"1"})):
    w1,g1,_,_,_=run(exe,1,extra)
    w2,g2,dec,s2,c2=run(exe,600,extra)
    print("%-10s w1=%.2f w2=%.2f span=%.2f gen=%d reported_dec=%.2f stepT_sum=%.2f steps=%d  outside=%.2f ms/step"%(
        tag,w1,w2,w2-w1,g2,dec,s2,c2,(1000*((w2-w1)-s2)/max(c2,1))),flush=True)
