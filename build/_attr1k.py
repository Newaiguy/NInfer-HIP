import subprocess, os, statistics, json
cwd=r"D:\ninfer-hip-migrate\build"
model=r"E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer"
base_env=dict(os.environ)
base_env["PATH"]=r"C:\Program Files\AMD\ROCm\7.2\bin;"+base_env["PATH"]
base_env["NINFER_STEP_T"]="1"
variants=[("full",{}),("skipMLP",{"NINFER_SKIP_MLP":"1"}),("skipATTN",{"NINFER_SKIP_ATTN":"1"}),
          ("skipGDNPROJ",{"NINFER_SKIP_GDNPROJ":"1"}),("skipMIXER",{"NINFER_SKIP_MIXER":"1"}),
          ("skipGEMV",{"NINFER_SKIP_GEMV":"1"})]
exes=["old6.exe","infer_mini_nordc.exe"]
out={}
for exe in exes:
    for name,extra in variants:
        env=dict(base_env); env.update(extra)
        cmd=[os.path.join(cwd,exe),model,"--tasks",r"..\tasks_long.txt","--ctx","16384","--max-new","60","--kv","rk4v4-e8"]
        try:
            p=subprocess.run(cmd,capture_output=True,text=True,encoding="utf-8",errors="replace",env=env,cwd=cwd,timeout=600)
        except Exception as e:
            out[exe+"|"+name]={"err":str(e)}; print(exe,name,"ERR",e,flush=True); continue
        ms=[float(l.split("ms=")[1]) for l in p.stderr.splitlines() if l.startswith("[step-t]")]
        end=[l for l in p.stdout.splitlines() if l.startswith("===END")]
        out[exe+"|"+name]={"rc":p.returncode,"n":len(ms),
                           "med":round(statistics.median(ms),2) if ms else None,
                           "mean":round(statistics.mean(ms),2) if ms else None,
                           "end":end[-1] if end else (p.stderr or "")[-160:]}
        print(exe,name,out[exe+"|"+name],flush=True)
json.dump(out,open(r"D:\ninfer-hip-migrate\build\_attr1k.json","w"),indent=1)
print("ALLDONE")
