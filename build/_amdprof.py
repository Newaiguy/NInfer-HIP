
import subprocess, os, re, collections
cwd=r"D:\ninfer-hip-migrate\build"
model=r"E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer"
base=dict(os.environ); base["PATH"]=r"C:\Program Files\AMD\ROCm\7.2\bin;"+base["PATH"]
REL=re.compile(r"hipLaunchKernel \( ([0-9A-F]+), \{(\d+),(\d+),(\d+)\}, \{(\d+),(\d+),(\d+)\}")
DUR=re.compile(r"duration: (\d+) us")
def run(exe,n=12):
    env=dict(base); env["AMD_LOG_LEVEL"]="3"
    p=subprocess.run([os.path.join(cwd,exe),model,"--tasks",r"..\tasks_long.txt","--ctx","16384","--max-new",str(n),"--kv","rk4v4-e8"],
                     capture_output=True,text=True,encoding="utf-8",errors="replace",env=env,cwd=cwd,timeout=1800)
    st=p.stderr.splitlines()
    tab=collections.defaultdict(lambda:[0,0])
    pend=None
    for ln in st:
        m=REL.search(ln)
        if m:
            ptr=m.group(1); g=m.group(2)+"x"+m.group(3); b=m.group(6)
            pend=(ptr,g,b); continue
        d=DUR.search(ln)
        if d and pend:
            e=tab[pend]; e[0]+=1; e[1]+=int(d.group(1)); pend=None
    return tab
A=run("old6.exe"); B=run("infer_mini_nordc.exe")
print("total_us old6=%.0f cur=%.0f  launches %d / %d"%(sum(v[1] for v in A.values()),sum(v[1] for v in B.values()),
      sum(v[0] for v in A.values()),sum(v[0] for v in B.values())))
rows=[]
for k in set(A)|set(B):
    a=A.get(k,[0,0]); b=B.get(k,[0,0])
    rows.append((abs(b[1]-a[1]),k,a,b))
rows.sort(reverse=True)
print("%-18s %-6s %-6s | %8s %8s | %8s %8s | %s"%("ptr","grid","blk","n_old","n_cur","us_old","us_cur","delta_us"))
for d,k,a,b in rows[:25]:
    print("%-18s %-6s %-6s | %8d %8d | %8d %8d | %+8d"%(k[0],k[1],k[2],a[0],b[0],a[1],b[1],b[1]-a[1]))
