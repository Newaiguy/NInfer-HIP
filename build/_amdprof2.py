
import subprocess, os, re, json, collections
cwd=r"D:\ninfer-hip-migrate\build"
model=r"E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer"
base=dict(os.environ); base["PATH"]=r"C:\Program Files\AMD\ROCm\7.2\bin;"+base["PATH"]
REL=re.compile(r"hipLaunchKernel \( ([0-9A-F]+), \{(\d+),(\d+),(\d+)\}, \{(\d+),(\d+),(\d+)\}")
DUR=re.compile(r"duration: (\d+) us")
def parse(exe,n=12):
    env=dict(base); env["AMD_LOG_LEVEL"]="3"
    p=subprocess.run([os.path.join(cwd,exe),model,"--tasks",r"..\tasks_long.txt","--ctx","16384","--max-new",str(n),"--kv","rk4v4-e8"],
                     capture_output=True,text=True,encoding="utf-8",errors="replace",env=env,cwd=cwd,timeout=1800)
    seq=[]; pend=None
    for ln in p.stderr.splitlines():
        m=REL.search(ln)
        if m:
            pend=(int(m.group(2)),int(m.group(6))); continue
        d=DUR.search(ln)
        if d and pend:
            seq.append([pend[0],pend[1],int(d.group(1))]); pend=None
    return seq
A=parse("old6.exe"); B=parse("infer_mini_nordc.exe")
json.dump({"old6":A,"cur":B},open(os.path.join(cwd,"_amdprof.json"),"w"))
print("seq len",len(A),len(B))
agg=collections.defaultdict(lambda:[0,0,0,0])
for i in range(min(len(A),len(B))):
    k=(A[i][0],A[i][1])
    e=agg[k]; e[0]+=1; e[1]+=A[i][2]; e[2]+=B[i][2]
rows=sorted(agg.items(), key=lambda kv:-(kv[1][2]-kv[1][1]))
tot=sum(v[1] for v in agg.values()); tot2=sum(v[2] for v in agg.values())
print("totals us old6=%d cur=%d"%(tot,tot2))
print("%-16s %5s %10s %10s %9s %9s"%("grid x blk","n","us_old","us_cur","avg_old","avg_cur"))
for k,v in rows[:20]:
    print("%-16s %5d %10d %10d %9.1f %9.1f"%("%dx%d"%(k[0],k[1]),v[0],v[1],v[2],v[1]/v[0],v[2]/v[0]))
