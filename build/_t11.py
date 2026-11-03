import subprocess, os, time
env=dict(os.environ); env['NINFER_ARGV']='1'
t=time.time()
f=open(r'D:\ninfer-hip-migrate\build\_bat_in4.txt','rb')
r=subprocess.run(['cmd','/c',r'D:\ninfer-hip-migrate\build\chat_dbg2.bat'],stdin=f,capture_output=True,timeout=900)
f.close()
out=r.stdout.decode('utf-8','replace'); err=r.stderr.decode('utf-8','replace')
print('rc',r.returncode,'elapsed %.1f'%(time.time()-t))
print('BANNER', 'NInfer-HIP chat' in out)
print('ARGV_LINES', [l for l in err.splitlines() if l.startswith('[argv]')])
print('--- stdout tail ---'); print(out[-1500:])
print('--- stderr tail ---'); print(err[-900:])