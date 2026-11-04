
import subprocess, os, time, statistics
root=r"D:\ninfer-hip-migrate"; cwd=os.path.join(root,"build")
env=dict(os.environ); env["PATH"]="C:\\Program Files\\AMD\\ROCm\\7.2\\bin;"+env["PATH"]
model=r"E:\\ninfer-models\\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer"
e=dict(env); e["NINFER_STEP_T"]="1"
def one(exe,mn):
    cmd=[exe,model,"--tasks",r"..\tasks_long.txt","--ctx","16384","--max-new",str(mn),"--kv","rk4v4-e8"]
    t0=time.time(); p=subprocess.run(cmd,capture_output=True,text=True,env=e,cwd=cwd,errors="replace")
    w=time.time()-t0
    ms=[float(l.split("ms=")[1]) for l in p.stderr.splitlines() if l.startswith("[step-t]")]
    end=[l for l in p.stdout.splitlines() if l.startswith("===END")]
    gen=0
    if end:
        for tok in end[-1].split():
            if tok.startswith("gen="): gen=int(tok[4:])
    return w,gen,(sum(ms) if ms else 0.0)
res={}
for tag in ["old6","cur"]:
    exe=os.path.join(cwd,"old6.exe" if tag=="old6" else "infer_mini_nordc.exe")
    for mn in [200,400,600]:
        ws=[]
        for i in range(2):
            w,gen,s=one(exe,mn); ws.append((w,gen,s))
            print(tag,mn,"wall=%.2f gen=%d sum_ms=%.0f"%(w,gen,s),flush=True)
        res[(tag,mn)]=statistics.median([x[0] for x in ws])
print()
for tag in ["old6","cur"]:
    p200,p400,p600=res[(tag,200)],res[(tag,400)],res[(tag,600)]
    print(tag,"wall200=%.2f wall400=%.2f wall600=%.2f  slope400-200=%.3f ms/tok  slope600-400=%.3f"%(
        p200,p400,p600,(p400-p200)/200*1000,(p600-p400)/200*1000))
