import subprocess, shutil
shutil.copy(r'D:\ninfer-hip-migrate\publish\ninfer-hip\harness\launchers\chat.bat', r'D:\ninfer-hip-migrate\build\chat_test.bat')
inp=r'D:\ninfer-hip-migrate\build\_bat_in2.txt'
open(inp,'w',encoding='utf-8',newline='').write('1'+chr(13)+chr(10)+'用一个词回答：法国的首都是哪里？'+chr(13)+chr(10)+'/stats'+chr(13)+chr(10)+'/exit'+chr(13)+chr(10))
f=open(inp,'rb')
r=subprocess.run(['cmd','/c',r'D:\ninfer-hip-migrate\build\chat_test.bat'],stdin=f,capture_output=True,timeout=900)
f.close()
open(r'D:\ninfer-hip-migrate\build\_bat_out.txt','wb').write(r.stdout)
print('rc',r.returncode,'out',len(r.stdout))