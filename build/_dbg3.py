import subprocess
inp=r'D:\ninfer-hip-migrate\build\_bat_in4.txt'
f=open(inp,'rb')
r=subprocess.run(['cmd','/c',r'D:\ninfer-hip-migrate\build\chat_dbg2.bat'],stdin=f,capture_output=True,timeout=600)
f.close()
out=r.stdout.decode('utf-8','replace')
err=r.stderr.decode('utf-8','replace')
print('=== STDOUT LEN',len(out))
print(out.replace(chr(13),''))
print('=== STDERR LEN',len(err))
print(err[-800:])