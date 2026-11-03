import subprocess,json,os,sys
tok=open(r'D:\ninfer-hip-migrate\build\_tok.txt').read().strip()
rel=429969948
jobs=[
 (r'D:\ninfer-hip-migrate\build\infer_mini_nordc.exe','ninfer_mini_nordc.exe'),
 (r'D:\ninfer-hip-migrate\publish\ninfer-hip\harness\launchers\chat.bat','chat.bat'),
]
for path,name in jobs:
    size=os.path.getsize(path)
    cmd=['curl.exe','-sS','--max-time','1800','-X','POST',
         'https://uploads.github.com/repos/Newaiguy/NInfer-HIP/releases/%d/assets?name=%s'%(rel,name),
         '-H','Authorization: Bearer '+tok,
         '-H','Content-Type: application/octet-stream',
         '-H','Accept: application/vnd.github+json',
         '--data-binary','@'+path]
    r=subprocess.run(cmd,capture_output=True)
    out=r.stdout.decode('utf-8','replace')
    print(name,'local',size,'rc',r.returncode)
    try:
        j=json.loads(out); print('  asset id',j.get('id'),'size',j.get('size'),'digest',j.get('digest'),'state',j.get('state'))
    except Exception as e: print('  parse fail',e,out[:300])