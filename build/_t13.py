import subprocess
src=r'D:\ninfer-hip-migrate\publish\ninfer-hip\harness\launchers\chat.bat'
s=open(src,'rb').read().decode('utf-8')
s=s.replace('"%EXE%" "%MODEL%" --chat %ARGS%', 'for %%F in ("%EXE%") do @echo SZ=%%~zF'+chr(13)+chr(10)+'set NINFER_ARGV=1'+chr(13)+chr(10)+'"%EXE%" "%MODEL%" --chat %ARGS%')
open(r'D:\ninfer-hip-migrate\build\chat_dbg4.bat','w',encoding='utf-8',newline='').write(s)
f=open(r'D:\ninfer-hip-migrate\build\_bat_in4.txt','rb')
r=subprocess.run(['cmd','/c',r'D:\ninfer-hip-migrate\build\chat_dbg4.bat'],stdin=f,capture_output=True,timeout=300)
f.close()
out=r.stdout.decode('utf-8','replace'); err=r.stderr.decode('utf-8','replace')
print('rc',r.returncode)
i=out.find('SZ=')
print(out[i:i+300] if i>=0 else out[-300:])
print('ARGV:', [l for l in err.splitlines() if l.startswith('[argv]')][:3])
print('BANNER','NInfer-HIP chat' in out)