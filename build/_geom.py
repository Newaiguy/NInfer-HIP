
import subprocess, os, re
from collections import Counter
root=r"D:\ninfer-hip-migrate"; cwd=os.path.join(root,"build")
e=dict(os.environ); e["PATH"]="C:\\Program Files\\AMD\\ROCm\\7.2\\bin;"+e["PATH"]
e["AMD_LOG_LEVEL"]="3"
model=r"E:\\ninfer-models\\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer"
pat=re.compile(r"hipLaunchKernel \( (\w+), \{(\d+),\s*(\d+),\s*(\d+)\}, \{(\d+),\s*(\d+),\s*(\d+)\}")
def go(exe):
    cmd=[exe,model,"--tasks",r"..\tasks_one.txt","--ctx","16384","--max-new","4","--kv","rk4v4-e8"]
    p=subprocess.run(cmd,capture_output=True,text=True,env=e,cwd=cwd,errors="replace")
    cnt=Counter()
    names=[]
    for l in (p.stdout+p.stderr).splitlines():
        m=pat.search(l)
        if m:
            g=(int(m.group(2)),int(m.group(5)))
            cnt[g]+=1
            names.append(m.group(1))
    return cnt,names
c1,n1=go(os.path.join(cwd,"old6.exe"))
c2,n2=go(os.path.join(cwd,"infer_mini_nordc.exe"))
print("total launches old6=%d cur=%d"%(sum(c1.values()),sum(c2.values())))
allg=sorted(set(c1)|set(c2), key=lambda x:-c1.get(x,0))
print("%-14s %8s %8s"%("(grid,block)","old6","cur"))
for g in allg:
    a,b=c1.get(g,0),c2.get(g,0)
    flag="" if a==b else "  <<<"
    print("%-14s %8d %8d%s"%(str(g),a,b,flag))
