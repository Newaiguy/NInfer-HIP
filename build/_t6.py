import subprocess
bat=r'D:\ninfer-hip-migrate\build\_mini_run.bat'
line='@echo off'+chr(13)+chr(10)+'"D:\\ninfer-hip-migrate\\build\\infer_mini_nordc.exe" "E:\\ninfer-models\\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer" --chat --ctx 16384 --kv rk4v4-e8 --spec mtp --draft-tokens 2 --max-new 512'+chr(13)+chr(10)
open(bat,'w',encoding='utf-8',newline='').write(line)
inp=r'D:\ninfer-hip-migrate\build\_min_in.txt'
open(inp,'w',encoding='utf-8',newline='').write('/exit'+chr(13)+chr(10))
f=open(inp,'rb')
r=subprocess.run(['cmd','/c',bat],stdin=f,capture_output=True,timeout=600)
f.close()
out=r.stdout.decode('utf-8','replace')
print('rc',r.returncode,'chat-banner',('NInfer-HIP chat' in out))
print(out[:300].replace(chr(10),' | '))