
import subprocess, os, time, statistics
root=r"D:\ninfer-hip-migrate"; cwd=os.path.join(root,"build")
env=dict(os.environ); env["PATH"]=r"C:\Program Files\AMD\ROCm\7.2\bin;"+env["PATH"]
model=r"E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer"
e=dict(env); e["NINFER_STEP_T"]="1"
def wall(exe,mn):
    cmd=[exe,model,"--tasks",r"..\tasks_long.txt","--ctx","16384","--max-new",str(mn),"--kv","rk4v4-e8"]
    t0=time.time(); p=subprocess.run(cmd,capture_output=True,text=True,env=e,cwd=cwd,errors="replace")
    w=time.time()-t0
    end=[l for l in p.stdout.splitlines() if l.startswith("===END")]
    gen=0
    if end:
        for tok in end[-1].split():
            if tok.startswith("gen="): gen=int(tok[4:])
    return w,gen,end[-1] if end else ""
for tag in ["old6","cur"]:
    exe=os.path.join(cwd,"old6.exe" if tag=="old6" else "infer_mini_nordc.exe")
    ws=[]
    for i in range(3):
        w,gen,end=wall(exe,1); ws.append(w)
        print(tag,"n1 wall=%.2f gen=%d"%(w,gen), end[-60:])
    print(tag,"n1 median %.2f"%statistics.median(ws))
