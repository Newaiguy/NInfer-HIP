import subprocess
def mk(p, with_chcp):
    lines=['@echo off']
    if with_chcp: lines.append('chcp 65001 >nul')
    lines += ['setlocal EnableDelayedExpansion','set "X="','set /p "X=choose: "','echo GOT=[!X!]']
    open(p,'w',encoding='utf-8',newline=chr(13)+chr(10)).write(chr(13)+chr(10).join(lines)+chr(13)+chr(10))
inp=r'D:\ninfer-hip-migrate\build\_tin.txt'
open(inp,'w',encoding='utf-8',newline=chr(10)).write('7'+chr(10)+'8'+chr(10))
for name,chcp in (('A',True),('B',False)):
    p=r'D:\ninfer-hip-migrate\build\_t_%s.bat'%name
    mk(p,chcp)
    f=open(inp,'rb')
    r=subprocess.run(['cmd','/c',p],stdin=f,capture_output=True,timeout=120)
    f.close()
    print(name,'chcp' if chcp else 'no-chcp','rc',r.returncode,'OUT',r.stdout.decode('utf-8','replace').strip().replace(chr(10),' | '))