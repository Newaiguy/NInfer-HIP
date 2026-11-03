import json,subprocess
tok=open(r'D:\ninfer-hip-migrate\build\_tok.txt').read().strip()
r=subprocess.run(['curl.exe','-sS','-H','Authorization: Bearer '+tok,'https://api.github.com/repos/Newaiguy/NInfer-HIP/releases/429969948'],capture_output=True)
j=json.loads(r.stdout.decode('utf-8','replace'))
print('tag',j['tag_name'],'prerelease',j['prerelease'],'name',j['name'])
for a in j.get('assets',[]): print(' asset',a['name'],a['size'],a['state'])
r2=subprocess.run(['curl.exe','-sS','-H','Authorization: Bearer '+tok,'https://api.github.com/repos/Newaiguy/NInfer-HIP/git/ref/heads/main'],capture_output=True)
print('remote main', json.loads(r2.stdout.decode('utf-8','replace'))['object']['sha'])