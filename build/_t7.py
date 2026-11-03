import subprocess
bat=r'D:\ninfer-hip-migrate\build\_mini_run2.bat'
L=['@echo off','set "PATH=%PATH%;C:\\Program Files\\AMD\\ROCm\\7.2\\bin"','"D:\\ninfer-hip-migrate\\build\\infer_mini_nordc.exe" "E:\\ninfer-models\\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer" --chat --ctx 16384 --kv rk4v4-e8 --spec mtp --draft-tokens 2 --max-new 8']
open(bat,'w',encoding='utf-8',newline='').write(chr(13)+chr(10).join(L)+chr(13)+chr(10))
inp=r'D:\ninfer-hip-migrate\build\_min_in.txt'
f=open(inp,'rb')
r=subprocess.run(['cmd','/c',bat],stdin=f,capture_output=True,timeout=600)
f.close()
out=r.stdout.decode('utf-8','replace')
print('rc',r.returncode,'chat-banner',('NInfer-HIP chat' in out),'|',out[:160].replace(chr(10),' '))