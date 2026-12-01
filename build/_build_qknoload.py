import sys, os, subprocess, hashlib
R='D:/ninfer-hip-migrate'; sys.path.insert(0,R+'/probe_rebuilt'); import full_rebuild as fr
LIB=os.path.join(fr.OUT,'ninfer_hip.lib'); AR=fr.ROCM_BIN+'/llvm-ar.exe'
listing=subprocess.run([AR,'t',LIB],capture_output=True,text=True).stdout.split()
TUS=['ops/softmax_attention/dense/causal_cache/prompt.cu']
objs=[]
for REL in TUS:
    src=os.path.join(fr.SRC,REL); base=REL.replace('/','_')
    name=base+'.obj' if (base+'.obj') in listing else base+'.o'
    obj=os.path.join(fr.OUT,name)
    cmd=[os.path.join(fr.ROCM_BIN,'hipcc.exe'),'--offload-arch=gfx1201','-mno-wavefrontsize64','-std=c++20','-O2','-D__HIP_PLATFORM_AMD__','-D__CUDACC__','-DGGML_USE_HIP','-DRDNA4','-DNINFER_HW_WMMMA','-DNINFER_K_TILE','-DNINFER_ACCEPT_FORCE_SINGLE','-DNINFER_PROBE_QK_NOLOAD']+fr.COMMON_INCS+['-c',src,'-o',obj]
    print('COMPILE',REL,'->',name,flush=True)
    r=subprocess.run(cmd,capture_output=True,text=True,errors='replace',env=fr.ENV,timeout=5400)
    if r.returncode!=0:
        print('FAIL',REL,flush=True)
        for l in (r.stderr or '').splitlines():
            if 'error' in l.lower(): print('  ',l,flush=True)
        sys.exit(3)
    objs.append(obj)
print('AR',subprocess.run([AR,'rcs',LIB]+objs,capture_output=True,text=True).returncode,flush=True)
after=subprocess.run([AR,'t',LIB],capture_output=True,text=True).stdout.split()
print('MEMBERS',len(listing),'->',len(after),flush=True)
EXE=R+'/build/infer_mini_qknoload.exe'
r3=subprocess.run([sys.executable,R+'/build/_link_mini_ptq.py','mini_main.obj',EXE],capture_output=True,text=True,errors='replace',cwd=R,timeout=3000)
print('LINK',r3.returncode,(r3.stdout or '')[-300:],flush=True)
if r3.returncode==0:
    d=open(EXE,'rb').read(); print('EXE',len(d),hashlib.sha256(d).hexdigest().upper(),flush=True)