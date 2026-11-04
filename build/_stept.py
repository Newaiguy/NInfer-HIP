import subprocess, os, statistics
cwd=r"D:\ninfer-hip-migrate\build"
exe=os.path.join(cwd,"infer_mini_nordc.exe")
model=r"E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer"
cmd=[exe,model,"--tasks",r"..\tasks_long.txt","--ctx","16384","--max-new","60","--kv","rk4v4-e8"]
env=dict(os.environ)
env["NINFER_STEP_T"]="1"
env["PATH"]=r"C:\Program Files\AMD\ROCm\7.2\bin;"+env["PATH"]
p=subprocess.run(cmd,capture_output=True,text=True,env=env,cwd=cwd)
ms=[float(l.split("ms=")[1]) for l in p.stderr.splitlines() if l.startswith("[step-t]")]
print("rc",p.returncode,"steps",len(ms))
if ms: print("median %.2f mean %.2f min %.2f max %.2f sum %.1f"%(statistics.median(ms),statistics.mean(ms),min(ms),max(ms),sum(ms)))
end=[l for l in p.stdout.splitlines() if l.startswith("===END")]
print(end[-1] if end else ("OUT:"+p.stdout[-200:]+" ERR:"+p.stderr[-300:]))
