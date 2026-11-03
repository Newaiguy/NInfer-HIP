import subprocess
src=r'D:\ninfer-hip-migrate\publish\ninfer-hip\harness\launchers\chat.bat'
s=open(src,'rb').read().decode('utf-8')
inj='echo EXE=[%EXE%]'+chr(13)+chr(10)+'dir "%EXE%" & echo XYZ'+chr(13)+chr(10)+'set NINFER_ARGV=1'+chr(13)+chr(10)+'"%EXE%" "%MODEL%" --chat %ARGS% 2> D:\\ninfer-hip-migrate\\build\\_argv.txt'+chr(13)+chr(10)+'echo RAN_RC=%ERRORLEVEL%'
s=s.replace('"%EXE%" "%MODEL%" --chat %ARGS%', inj)
open(r'D:\ninfer-hip-migrate\build\chat_dbg3.bat','w',encoding='utf-8',newline='').write(s)
f=open(r'D:\ninfer-hip-migrate\build\_bat_in4.txt','rb')
r=subprocess.run(['cmd','/c',r'D:\ninfer-hip-migrate\build\chat_dbg3.bat'],stdin=f,capture_output=True,timeout=600)
f.close()
out=r.stdout.decode('utf-8','replace')
i=out.find('EXE=[')
print(out[i:i+700])
try:
    print('=== argv file ==='); print(open(r'D:\ninfer-hip-migrate\build\_argv.txt','rb').read().decode('utf-8','replace')[:600])
except Exception as e: print('no argv file',e)