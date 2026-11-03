import subprocess,time,sys
exe=r'D:\ninfer-hip-migrate\build\infer_mini_nordc.exe'
art=r'E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer'
cmd=['python',r'D:\ninfer-hip-migrate\probe_rebuilt\run_capture.py',exe,art,'--chat','--think','--think-budget','512','--max-new','1500','--ctx','4096','--kv','rk4v4-e8']
inp='写一首七言绝句咏梅'+chr(10)+'/exit'+chr(10)
t=time.time()
r=subprocess.run(cmd,input=inp.encode('utf-8'),capture_output=True,timeout=600)
out=r.stdout.decode('utf-8','replace')
open(r'D:\ninfer-hip-migrate\build\_tc.txt','w',encoding='utf-8').write(out)
print('elapsed %.1f'%(time.time()-t))
print(out[-2500:])