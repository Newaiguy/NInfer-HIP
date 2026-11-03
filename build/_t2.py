import subprocess,os
open(r'D:\ninfer-hip-migrate\build\_t2.bat','w',encoding='ascii',newline=chr(13)+chr(10)).write('@echo off'+chr(13)+chr(10)+'set /p X=choose: '+chr(13)+chr(10)+'echo GOT=[%X%]'+chr(13)+chr(10))
inp=open(r'D:\ninfer-hip-migrate\build\_t1_in.txt','rb').read()
r=subprocess.run(['cmd','/c',r'D:\ninfer-hip-migrate\build\_t2.bat'],input=inp,capture_output=True)
print('OUT',r.stdout.decode('utf-8','replace'))
print('ERR',r.stderr.decode('utf-8','replace')[:200])