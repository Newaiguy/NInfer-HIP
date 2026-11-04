
import os,subprocess,sys,re
ROOT=r"D:\ninfer-hip-migrate"; PY=sys.executable
env=dict(os.environ); env["PATH"]="C:\\Program Files\\AMD\\ROCm\\7.2\\bin;"+env["PATH"]
env["NINFER_PROFILE_PREFILL"]="1"
MODEL=r"E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer"
for name,exe in (("old6",r"build\old6.exe"),("cur",r"build\infer_mini_nordc.exe")):
    cmd=[PY,os.path.join(ROOT,"probe_rebuilt","run_capture.py"),os.path.join(ROOT,exe),MODEL,
         "--tasks",os.path.join(ROOT,"tasks_cp32km.txt"),"--ctx","131072","--max-new","1","--kv","rk4v4-e8"]
    r=subprocess.run(cmd,cwd=ROOT,capture_output=True,text=True,env=env,errors="replace")
    txt=(r.stdout or "")
    chunks=[(int(a),float(b),float(c)) for a,b,c in re.findall(r"\[prefill-chunk\] cursor=(\d+) processed=\d+ chunk_wall=([0-9.]+) ms, host_between=([0-9.]+) ms",txt)]
    p=re.search(r"prefill=([0-9.]+)",txt)
    print(name,"prefill",p.group(1) if p else "?","nchunks",len(chunks))
    if chunks:
        w=[c[1] for c in chunks]; h=[c[2] for c in chunks]
        print("   wall first5",[round(x,1) for x in w[:5]],"last3",[round(x,1) for x in w[-3:]])
        print("   sum_wall %.0f  sum_host %.0f  mean_wall %.1f"%(sum(w),sum(h),sum(w)/len(w)))
