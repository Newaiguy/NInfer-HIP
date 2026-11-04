
import subprocess, os, statistics
root=r"D:\ninfer-hip-migrate"; cwd=os.path.join(root,"build")
base=dict(os.environ); base["PATH"]="C:\\Program Files\\AMD\\ROCm\\7.2\\bin;"+base["PATH"]; base["NINFER_STEP_T"]="1"
model=r"E:\\ninfer-models\\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer"
def run(exe,v):
    e=dict(base); e.update(v)
    cmd=[exe,model,"--tasks",r"..\tasks_long.txt","--ctx","16384","--max-new","600","--kv","rk4v4-e8"]
    p=subprocess.run(cmd,capture_output=True,text=True,env=e,cwd=cwd,errors="replace")
    ms=[float(l.split("ms=")[1]) for l in p.stderr.splitlines() if l.startswith("[step-t]")]
    end=[l for l in p.stdout.splitlines() if l.startswith("===END")]
    return ms,(end[-1][-60:] if end else "NOEND")
for tag in ["old6","cur"]:
    exe=os.path.join(cwd,"old6.exe" if tag=="old6" else "infer_mini_nordc.exe")
    for name,v in [("full",{}),("skipSIMT",{"NINFER_SKIP_ATTN_SIMT":"1"}),("skipKV",{"NINFER_SKIP_ATTN":"1"})]:
        vals=[];tail=""
        for i in range(2):
            ms,tail=run(exe,v)
            if len(ms)>50: vals.append(statistics.median(ms))
        print("%-5s %-9s %s  %s"%(tag,name,("%.3f"%statistics.median(vals)) if vals else "NA",tail),flush=True)
