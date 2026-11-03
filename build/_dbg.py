import subprocess, shutil, io
src=r'D:\ninfer-hip-migrate\publish\ninfer-hip\harness\launchers\chat.bat'
s=open(src,'rb').read().decode('utf-8')
s=s.replace('"%EXE%" "%MODEL%" --chat %ARGS%', 'echo DBG CH=[%CH%] ARGS=[%ARGS%]'+chr(13)+chr(10)+'"%EXE%" "%MODEL%" --chat %ARGS%')
open(r'D:\ninfer-hip-migrate\build\chat_dbg.bat','w',encoding='utf-8',newline='').write(s)
inp=r'D:\ninfer-hip-migrate\build\_bat_in3.txt'
open(inp,'w',encoding='utf-8',newline='').write('1'+chr(13)+chr(10)+'/exit'+chr(13)+chr(10))
f=open(inp,'rb')
r=subprocess.run(['cmd','/c',r'D:\ninfer-hip-migrate\build\chat_dbg.bat'],stdin=f,capture_output=True,timeout=600)
f.close()
out=r.stdout.decode('utf-8','replace')
print(out[-500:])