import subprocess
f=open(r'D:\ninfer-hip-migrate\build\_bat_in4.txt','rb')
r=subprocess.run(['cmd','/c',r'D:\ninfer-hip-migrate\build\chat_min.bat'],stdin=f,capture_output=True,timeout=300)
f.close()
out=r.stdout.decode('utf-8','replace'); err=r.stderr.decode('utf-8','replace')
print('rc',r.returncode)
print(out[:400])
print('STDERR_HEAD:', repr(err[:300]))
print('ARGV:', [l for l in err.splitlines() if l.startswith('[argv]')])