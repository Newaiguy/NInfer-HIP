import subprocess, os, re, collections
cwd=r"D:\ninfer-hip-migrate\build"
model=r"E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer"
base=dict(os.environ); base["PATH"]=r"C:\Program Files\AMD\ROCm\7.2\bin;"+base["PATH"]
def run(exe):
    env=dict(base); env["AMD_LOG_LEVEL"]="3"
    cmd=[os.path.join(cwd,exe),model,"--tasks",r"..\tasks_long.txt","--ctx","16384","--max-new","20","--kv","rk4v4-e8"]
    p=subprocess.run(cmd,capture_output=True,text=True,encoding="utf-8",errors="replace",env=env,cwd=cwd,timeout=900)
    c=collections.Counter()
    for ln in p.stderr.splitlines():
        if "hipLaunchKernel" in ln or "LaunchKernel" in ln:
            m=re.search(r"kernel (&?[A-Za-z0-9_:<>,\. ]+)", ln)
            c[m.group(1).strip()[:60] if m else "?"]+=1
    return c
a=run("old6.exe"); b=run("infer_mini_nordc.exe")
print("total old6",sum(a.values()),"cur",sum(b.values()))
keys=sorted(set(a)|set(b))
for k in keys:
    if a.get(k,0)!=b.get(k,0):
        print("DIFF",k,a.get(k,0),b.get(k,0))
print("top old6",a.most_common(6))
print("top cur",b.most_common(6))
