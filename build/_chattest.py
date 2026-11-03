import subprocess, sys, os
ROOT=r'D:\ninfer-hip-migrate'
env=dict(os.environ)
env['PATH']=env['PATH']+r';C:\Program Files\AMD\ROCm\7.2\bin'
cmd=[r'D:\ninfer-hip-migrate\build\infer_mini_nordc.exe', r'E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer', '--chat','--ctx','8192','--kv','rk4v4-e8','--spec','mtp','--draft-tokens','2','--max-new','64']
inp='你好，用一句话介绍你自己。'+chr(10)+'再数到三。'+chr(10)+'/stats'+chr(10)+'/exit'+chr(10)
r=subprocess.run(cmd,input=inp.encode('utf-8'),capture_output=True,env=env,timeout=900)
sys.stdout.write(r.stdout.decode('utf-8','replace'))
sys.stdout.write('--- stderr tail ---'+chr(10)+r.stderr.decode('utf-8','replace')[-1200:])
print(chr(10)+'rc=%d'%r.returncode)