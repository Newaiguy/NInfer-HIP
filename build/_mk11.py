import os,subprocess
OUT=r'D:\ninfer-hip-migrate\build_nordc'; GZ=r'D:\ninfer-hip-migrate\build\_gz'
AR=r'C:\Program Files\AMD\ROCm\7.2\bin\llvm-ar.exe'
gz=[f for f in sorted(os.listdir(GZ)) if f.endswith(('.o','.obj'))]
allf=[f for f in sorted(os.listdir(OUT)) if f.endswith(('.o','.obj'))]
skip=('bench_','chk_vec','manual','_')
extra=[f for f in allf if f not in gz and not f.startswith(skip) and 'jinja' not in f]
fresh_vec=[f for f in allf if f.startswith('ops_linear_gguf_ggml_vec_')]
sel=[]
for f in gz:
    sel.append(os.path.join(OUT,f) if (f in fresh_vec) else os.path.join(GZ,f))
sel += [os.path.join(OUT,f) for f in extra]
lib=os.path.join(OUT,'ninfer_hip.lib')
if os.path.exists(lib): os.remove(lib)
lst=os.path.join(OUT,'_mem_h11.txt'); open(lst,'w').write('\n'.join(sel)+'\n')
r=subprocess.run([AR,'rcs',lib,'@'+lst],cwd=OUT,capture_output=True,text=True)
print('members=%d fresh_vec=%d rc=%d'%(len(sel),len(fresh_vec),r.returncode))