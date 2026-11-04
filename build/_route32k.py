
import os,subprocess,sys,re,collections
ROOT=r"D:\ninfer-hip-migrate"; PY=sys.executable
env=dict(os.environ); env["PATH"]="C:\\Program Files\\AMD\\ROCm\\7.2\\bin;"+env["PATH"]
env["NINFER_ATTN_TRACE"]="1"
MODEL=r"E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer"
for name,exe in (("old6",r"build\old6.exe"),("cur",r"build\infer_mini_nordc.exe")):
    cmd=[PY,os.path.join(ROOT,"probe_rebuilt","run_capture.py"),os.path.join(ROOT,exe),MODEL,
         "--tasks",os.path.join(ROOT,"tasks_cp32km.txt"),"--ctx","131072","--max-new","1","--kv","rk4v4-e8"]
    r=subprocess.run(cmd,cwd=ROOT,capture_output=True,text=True,env=env,errors="replace")
    txt=(r.stderr or "")+"\n"+(r.stdout or "")
    c=collections.Counter(re.findall(r"\[attn-route\].*", txt))
    p=re.search(r"prefill=([0-9.]+)",txt)
    print(name,"prefill",p.group(1) if p else "?")
    for k,v in c.most_common(8): print("   %5d  %s"%(v,k.strip()))
