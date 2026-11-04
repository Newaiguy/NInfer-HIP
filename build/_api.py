
import subprocess, os, re
from collections import Counter
root=r"D:\ninfer-hip-migrate"; cwd=os.path.join(root,"build")
e=dict(os.environ); e["PATH"]="C:\\Program Files\\AMD\\ROCm\\7.2\\bin;"+e["PATH"]
e["AMD_LOG_LEVEL"]="3"
model=r"E:\\ninfer-models\\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer"
pat=re.compile(r":3:(\w+)\.\w+\s*:\d+\s*:.*?\s(hip\w+|\w+)\s*\(")
def go(exe,mn):
    cmd=[exe,model,"--tasks",r"..\tasks_one.txt","--ctx","16384","--max-new",str(mn),"--kv","rk4v4-e8"]
    p=subprocess.run(cmd,capture_output=True,text=True,env=e,cwd=cwd,errors="replace")
    c=Counter()
    for l in (p.stdout+p.stderr).splitlines():
        m=pat.search(l)
        if m: c[m.group(1)]+=1
    return c
a=go(os.path.join(cwd,"old6.exe"),4)
b=go(os.path.join(cwd,"infer_mini_nordc.exe"),4)
a2=go(os.path.join(cwd,"old6.exe"),8)
b2=go(os.path.join(cwd,"infer_mini_nordc.exe"),8)
print("%-24s %8s %8s | per-step delta"%("api","old6","cur"))
for k in sorted(set(a)|set(b), key=lambda x:-(a.get(x,0)+b.get(x,0))):
    x,y=a.get(k,0),b.get(k,0)
    da=(a2.get(k,0)-x); db=(b2.get(k,0)-y)
    flag="" if x==y else "  <<<"
    print("%-24s %8d %8d | %d vs %d%s"%(k,x,y,da,db,flag))
