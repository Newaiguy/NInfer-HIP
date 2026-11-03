import subprocess, os
env=dict(os.environ); env['PATH']=env['PATH']+r';C:\Program Files\AMD\ROCm\7.2\bin'
line='"D:\\ninfer-hip-migrate\\build\\infer_mini_nordc.exe" "E:\\ninfer-models\\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer" --chat --ctx 16384 --kv rk4v4-e8 --spec mtp --draft-tokens 2 --max-new 512'
r=subprocess.run(['cmd','/c',line],stdin=subprocess.DEVNULL,capture_output=True,env=env,timeout=600)
print('rc',r.returncode)
print('OUT:',r.stdout.decode('utf-8','replace')[:200].replace(chr(10),' | '))
print('ERR has chat banner?', 'chat' in r.stdout.decode('utf-8','replace'))