
import subprocess, os, statistics, json
root=r"D:\ninfer-hip-migrate"; cwd=os.path.join(root,"build")
base=dict(os.environ); base["PATH"]="C:\\Program Files\\AMD\\ROCm\\7.2\\bin;"+base["PATH"]
base["NINFER_STEP_T"]="1"
model=r"E:\\ninfer-models\\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer"
def run(exe,vars_):
    e=dict(base); e.update(vars_)
    cmd=[exe,model,"--tasks",r"..\tasks_long.txt","--ctx","16384","--max-new","600","--kv","rk4v4-e8"]
    p=subprocess.run(cmd,capture_output=True,text=True,env=e,cwd=cwd,errors="replace")
    ms=[float(l.split("ms=")[1]) for l in p.stderr.splitlines() if l.startswith("[step-t]")]
    end=[l for l in p.stdout.splitlines() if l.startswith("===END")]
    return (statistics.median(ms) if len(ms)>50 else None), (end[-1][-70:] if end else "NOEND"), len(ms)
out={}
for tag in ["old6","cur"]:
    exe=os.path.join(cwd,"old6.exe" if tag=="old6" else "infer_mini_nordc.exe")
    for name,v in [("full",{}),("skipGDN",{"NINFER_SKIP_GDN":"1"}),("skipATTN",{"NINFER_SKIP_ATTN":"1"})]:
        vals=[];last=""
        for i in range(2):
            m,tail,n=run(exe,v)
            if m: vals.append(m)
            last=tail
        med=statistics.median(vals) if vals else None
        out[(tag,name)]=med
        print("%-6s %-9s median=%s  n=%d  %s"%(tag,name,("%.3f"%med) if med else "NA",len(vals),last),flush=True)
print()
for name in ["full","skipGDN","skipATTN"]:
    a,b=out[("old6",name)],out[("cur",name)]
    if a and b: print("%-9s old6=%.3f cur=%.3f diff=%+.3f"%(name,a,b,b-a))
a,b=out[("old6","skipGDN")],out[("cur","skipGDN")]
if a and b: print("recurrence cost old6=%.3f cur=%.3f"%(out[("old6","skipMIXER")] if False else 0,0))
