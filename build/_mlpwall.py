
import re, subprocess, os, sys
model=r'E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer'
os.chdir(r'D:\ninfer-hip-migrate')
import time
for exe in [r'build\old6.exe', r'build\infer_mini_nordc.exe']:
    for skip in ['0','1']:
        env=dict(os.environ)
        if skip=='1': env['NINFER_SKIP_MLP']='1'
        row=[]
        for n in (200,600):
            t0=time.time()
            p=subprocess.run([sys.executable, r'probe_rebuilt\run_capture.py', exe, model,
                              '--tasks','tasks_long.txt','--ctx','2048','--max-new',str(n),'--kv','rk4v4-e8'],
                             capture_output=True, text=True, errors='replace', env=env)
            w=time.time()-t0
            row.append(w)
        slope=(row[1]-row[0])/400.0*1000
        print('%s skipMLP=%s  wall200=%.2f wall600=%.2f  slope=%.2f ms/tok'%(exe,skip,row[0],row[1],slope))
