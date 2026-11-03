import subprocess,time,re
exe=r'D:\ninfer-hip-migrate\build\infer_mini_nordc.exe'
art=r'E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer'
cmd=['python',r'D:\ninfer-hip-migrate\probe_rebuilt\run_capture.py',exe,art,'--chat','--think','--think-budget','1000','--max-new','1200','--ctx','4096','--kv','rk4v4-e8']
inp='写首七言律诗，主题是满天风雪送一人'+chr(10)+'/exit'+chr(10)
t=time.time(); r=subprocess.run(cmd,input=inp.encode('utf-8'),capture_output=True,timeout=600)
out=r.stdout.decode('utf-8','replace')
open(r'D:\ninfer-hip-migrate\build\_tc3.txt','w',encoding='utf-8').write(out)
print('elapsed %.1f'%(time.time()-t))
i=out.find('forcing the answer')
print('---SEAM---')
print(out[max(0,i-500):i+1400] if i>=0 else out[-1600:])