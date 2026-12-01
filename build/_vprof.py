import os, re, subprocess, sys, hashlib
R='D:/ninfer-hip-migrate'; sys.path.insert(0,R+'/probe_rebuilt'); import full_rebuild as fr
OUT=fr.OUT; LIB=OUT+'/ninfer_hip.lib'; AR=fr.ROCM_BIN+'/llvm-ar.exe'
rel='models/qwen3_5/program/speculative/target_verification.cpp'
npm,err=fr.build_one(rel)
errs=[e for e in (err or []) if 'error' in str(e)]
print('TU','ERR' if errs else 'OK',flush=True)
for e in errs[:4]: print('E>',str(e)[:300])
if errs: sys.exit(1)
obj=OUT+'/'+rel.replace('/','_')+'.obj'
print('OBJ',obj,os.path.exists(obj),flush=True)
if not os.path.exists(obj): sys.exit(2)
subprocess.run([AR,'rcs',LIB,obj],check=True)
print('MEMBERS',len(subprocess.run([AR,'t',LIB],capture_output=True,text=True).stdout.split()),flush=True)
EXE=R+'/build/infer_mini_vprof.exe'
l=subprocess.run([sys.executable,R+'/build/_link_mini_ptq.py','mini_main.obj',EXE],capture_output=True,text=True,errors='replace',cwd=R,timeout=1800)
print('LINK',l.returncode,(l.stderr or '')[-200:],flush=True)
if l.returncode: sys.exit(5)
d=open(EXE,'rb').read(); print('EXE',len(d),hashlib.sha256(d).hexdigest().upper(),flush=True)
env=dict(os.environ); env['PATH']=fr.ROCM_BIN+';'+env.get('PATH','')
env['NINFER_PROFILE_DECODE']='1'; env.pop('NINFER_MMQ_IQ3S',None)
cmd=[EXE,'E:/ninfer-models/Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer','--tasks','tasks_8000tok.txt','--ctx','16384','--kv','rk4v4-e8','--no-think','--max-new','80','--spec','mtp','--draft-tokens','3']
p=subprocess.run(cmd,cwd=R,env=env,capture_output=True,encoding='utf-8',errors='replace',timeout=2400)
out=(p.stdout or '')+(p.stderr or '')
open(R+'/build/_vprof.log','w',encoding='utf-8').write(out)
for ln in out.splitlines():
    if '[verify-timing]' in ln or '[mtp-timing]' in ln or 'decode=' in ln: print(ln[:210])
print('ALL_DONE')
