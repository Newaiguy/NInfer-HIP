import os, subprocess, shutil, sys
R='D:/ninfer-hip-migrate'; B=R+'/build_nordc'
AR='C:/Program Files/AMD/ROCm/7.2/bin/llvm-ar.exe'
bak=B+'/ninfer_hip.lib.before_minblocks1.bak'
names=subprocess.run([AR,'t',bak],capture_output=True,text=True).stdout.split()
index={}
for root,_,files in os.walk(B):
    for f in files:
        if f.endswith('.o') or f.endswith('.obj'):
            index.setdefault(f,[]).append(os.path.join(root,f))
paths=[index[n][0] for n in names]
newlib=B+'/ninfer_hip.rebuilt.lib'
if os.path.exists(newlib): os.remove(newlib)
ok=True
for i in range(0,len(paths),40):
    chunk=paths[i:i+40]
    r=subprocess.run([AR,'rcs',newlib]+chunk,capture_output=True,text=True,errors='replace')
    if r.returncode!=0:
        print('AR_FAIL',i,(r.stderr or '')[:200]); ok=False; break
print('AR_OK',ok)
cnt=len(subprocess.run([AR,'t',newlib],capture_output=True,text=True).stdout.split())
print('NEW_MEMBERS',cnt,'SIZE',os.path.getsize(newlib))
if ok and cnt==len(names):
    shutil.copyfile(newlib,B+'/ninfer_hip.lib'); print('REPLACED_OK')
print('DONE')