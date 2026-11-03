import subprocess, os
exe=r'D:\ninfer-hip-migrate\build\infer_mini_nordc.exe'
print('size',os.path.getsize(exe),'mtime',__import__('time').ctime(os.path.getmtime(exe)))
env=dict(os.environ); env['PATH']=env['PATH']+r';C:\Program Files\AMD\ROCm\7.2\bin'
cmd=[exe, r'E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer','--chat','--ctx','16384','--kv','rk4v4-e8','--spec','mtp','--draft-tokens','2','--max-new','512']
r=subprocess.run(cmd,stdin=subprocess.DEVNULL,capture_output=True,env=env,timeout=600)
out=r.stdout.decode('utf-8','replace'); err=r.stderr.decode('utf-8','replace')
print('rc',r.returncode)
print('OUT:',out[:300].replace(chr(10),' | '))
print('ERR tail:',err[-300:].replace(chr(10),' | '))