import subprocess,time
exe=r'D:\ninfer-hip-migrate\build\infer_mini_nordc.exe'
art=r'E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer'
cmd=['python',r'D:\ninfer-hip-migrate\probe_rebuilt\run_capture.py',exe,art,'--think','--tasks',r'D:\ninfer-hip-migrate\tasks_thinktiny.txt','--ctx','2048','--max-new','600','--kv','rk4v4-e8']
t=time.time(); r=subprocess.run(cmd,capture_output=True,timeout=600)
out=r.stdout.decode('utf-8','replace')
open(r'D:\ninfer-hip-migrate\build\_tiny.txt','w',encoding='utf-8').write(out)
print('elapsed %.1f'%(time.time()-t))
import re
m=re.search(r'===END[^\n]*',out); print(m.group(0) if m else 'no END')
i=out.find('===REASONING')
print('reasoning chars', (out.find('===END')-i) if i>=0 else -1)
print(out[i:i+300] if i>=0 else out[:300])