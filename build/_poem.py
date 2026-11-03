import subprocess,time
exe=r'D:\ninfer-hip-migrate\build\infer_mini_nordc.exe'
art=r'E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer'
cmd=['python',r'D:\ninfer-hip-migrate\probe_rebuilt\run_capture.py',exe,art,'--think','--tasks',r'D:\ninfer-hip-migrate\tasks_poem.txt','--ctx','8192','--max-new','4096','--kv','rk4v4-e8']
t=time.time()
r=subprocess.run(cmd,capture_output=True,timeout=900)
out=r.stdout.decode('utf-8','replace')
open(r'D:\ninfer-hip-migrate\build\_poem.txt','w',encoding='utf-8').write(out)
print('elapsed %.1f'%(time.time()-t),'chars',len(out))
print('has REASONING marker', '===REASONING' in out)
print(out[:400])