import subprocess, re, sys, os
ROOT=r"D:\ninfer-hip-migrate"
MODEL=r"E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer"
def run(exe):
    cmd=[sys.executable, os.path.join(ROOT,'probe_rebuilt','run_capture.py'), exe, MODEL,
         '--tasks', os.path.join(ROOT,'tasks_cp8km.txt'), '--ctx','16384','--max-new','12','--kv','rk4v4-e8']
    out=subprocess.run(cmd,cwd=ROOT,capture_output=True,text=True,errors='replace').stdout
    d=re.search(r'===END cp8km===.*?prefill=([0-9.]+) decode=([0-9.]+)',out)
    return (float(d.group(1)),float(d.group(2))) if d else (0,0)
res={'old6':[], 'cur':[]}
for i in range(3):
    for tag,exe in (('old6', os.path.join(ROOT,'build','old6.exe')), ('cur', os.path.join(ROOT,'build','infer_mini_nordc.exe'))):
        p,d=run(exe); res[tag].append(d)
        print(tag, round(d,3), flush=True)
for k,v in res.items():
    print(k,'median',round(sorted(v)[len(v)//2],3),v)
