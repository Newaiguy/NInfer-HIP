
import subprocess, os, time, statistics
root=r"D:\ninfer-hip-migrate"; cwd=os.path.join(root,"build")
e=dict(os.environ); e["PATH"]="C:\\Program Files\\AMD\\ROCm\\7.2\\bin;"+e["PATH"]
model=r"E:\\ninfer-models\\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer"
def wall(exe,mn,ctx=16384):
    cmd=[exe,model,"--tasks",r"..\tasks_long.txt","--ctx",str(ctx),"--max-new",str(mn),"--kv","rk4v4-e8"]
    t0=time.time(); p=subprocess.run(cmd,capture_output=True,text=True,env=e,cwd=cwd,errors="replace")
    w=time.time()-t0
    end=[l for l in p.stdout.splitlines() if l.startswith("===END")]
    return w,(end[-1] if end else "NOEND")
print("baseline load wall (max-new 1):")
for tag in ["old6","cur"]:
    exe=os.path.join(cwd,"old6.exe" if tag=="old6" else "infer_mini_nordc.exe")
    w,_=wall(exe,1); print(tag,"loadwall=%.2f"%w,flush=True)
print("long decode wall (max-new 6000):")
for rep in range(2):
    for tag in ["old6","cur"]:
        exe=os.path.join(cwd,"old6.exe" if tag=="old6" else "infer_mini_nordc.exe")
        w,end=wall(exe,6000)
        print("rep%d %-5s wall=%.2f  %s"%(rep,tag,w,end[-58:]),flush=True)
