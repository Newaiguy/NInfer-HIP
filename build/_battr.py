import subprocess, os, shutil
dst=r'D:\ninfer-hip-migrate\build\chat_test.bat'
shutil.copy(r'D:\ninfer-hip-migrate\publish\ninfer-hip\harness\launchers\chat.bat', dst)
inp=('1'+chr(10)+'用一个词回答：法国的首都是哪里？'+chr(10)+'/stats'+chr(10)+'/exit'+chr(10)).encode('utf-8')
r=subprocess.run(['cmd','/c',dst],input=inp,capture_output=True,timeout=900)
open(r'D:\ninfer-hip-migrate\build\_bat_out.txt','wb').write(r.stdout)
print('rc',r.returncode,'out bytes',len(r.stdout))