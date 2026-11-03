import subprocess, os
env=dict(os.environ); env['NINFER_ARGV']='1'
f=open(r'D:\ninfer-hip-migrate\build\_bat_in4.txt','rb')
r=subprocess.run(['cmd','/c',r'D:\ninfer-hip-migrate\build\chat_dbg2.bat'],stdin=f,capture_output=True,timeout=600,env=env)
f.close()
err=r.stderr.decode('utf-8','replace')
for line in err.splitlines():
    if line.startswith('[argv]'): print(line)
print('--- chat banner?', 'NInfer-HIP chat' in r.stdout.decode('utf-8','replace'))