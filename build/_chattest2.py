import subprocess, os
ROOT=r'D:\ninfer-hip-migrate'
env=dict(os.environ)
env['PATH']=env['PATH']+r';C:\Program Files\AMD\ROCm\7.2\bin'
cmd=[r'D:\ninfer-hip-migrate\build\infer_mini_nordc.exe', r'E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer', '--chat','--ctx','8192','--kv','rk4v4-e8','--spec','mtp','--draft-tokens','2','--max-new','96']
inp='你好，用一句话介绍你自己。'+chr(10)+'再数到三。'+chr(10)+'/stats'+chr(10)+'/exit'+chr(10)
r=subprocess.run(cmd,input=inp.encode('utf-8'),capture_output=True,env=env,timeout=900)
out=r.stdout.decode('utf-8','replace')
err=r.stderr.decode('utf-8','replace')
with open(r'D:\ninfer-hip-migrate\build\_chattest2.txt','w',encoding='utf-8') as f:
    f.write(out)
    f.write(chr(10)+'=== stderr (filtered) ==='+chr(10))
    for line in err.splitlines():
        if line.startswith('[mtp-diag]') or line.startswith('[rmsnorm-ptr]'): continue
        f.write(line+chr(10))
print('rc=',r.returncode,'outlen',len(out))