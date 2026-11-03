import json,subprocess
tok=open(r'D:\ninfer-hip-migrate\build\_tok.txt').read().strip()
cmd=['curl.exe','-sS','-X','POST','https://api.github.com/repos/Newaiguy/NInfer-HIP/releases',
     '-H','Authorization: Bearer '+tok,
     '-H','Content-Type: application/json; charset=utf-8',
     '-H','Accept: application/vnd.github+json',
     '--data-binary','@D:\\ninfer-hip-migrate\\build\\_rel3.json']
r=subprocess.run(cmd,capture_output=True)
out=r.stdout.decode('utf-8','replace')
print(r.returncode, out[:400])
try:
    j=json.loads(out); print('ID',j.get('id'),'URL',j.get('html_url'))
    open(r'D:\ninfer-hip-migrate\build\_rel3_id.txt','w').write(str(j.get('id')))
except Exception as e: print('parse fail',e)