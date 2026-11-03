import subprocess, os, time
exe=r'D:\ninfer-hip-migrate\build\infer_mini_nordc.exe'
print('size',os.path.getsize(exe),'mtime',time.ctime(os.path.getmtime(exe)))
env=dict(os.environ); env['PATH']=env['PATH']+r';C:\Program Files\AMD\ROCm\7.2\bin'
for tag,extra in (('chat',['--chat']),('nochat',[])):
    cmd=[exe, r'E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer']+extra+['--ctx','16384','--kv','rk4v4-e8','--max-new','8']
    r=subprocess.run(cmd,stdin=subprocess.DEVNULL,capture_output=True,env=env,timeout=600)
    out=r.stdout.decode('utf-8','replace')
    print(tag,'rc',r.returncode,'banner' if 'NInfer-HIP chat' in out else 'NO-BANNER','|',out[:80].replace(chr(10),' '))