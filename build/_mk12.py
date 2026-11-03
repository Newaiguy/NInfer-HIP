import os,subprocess
OUT=r'D:\ninfer-hip-migrate\build_nordc'; GZ=r'D:\ninfer-hip-migrate\build\_gz'
AR=r'C:\Program Files\AMD\ROCm\7.2\bin\llvm-ar.exe'
OD=r'C:\Program Files\AMD\ROCm\7.2\bin\llvm-objdump.exe'
syms=['quantize_vector_activation','vector_swiglu','quantize_matrix_activation','gather_columns','dequantized_product','dequantize_rows']
gz=[f for f in sorted(os.listdir(GZ)) if f.endswith(('.o','.obj'))]
allf=[f for f in sorted(os.listdir(OUT)) if f.endswith(('.o','.obj'))]
gzset=set(gz)
extras=[f for f in allf if f not in gzset and not f.startswith(('bench_','chk_vec'))]
def defs(p):
    try:
        o=subprocess.run([OD,'-t',p],capture_output=True,text=True,timeout=120).stdout
    except Exception:
        return set()
    s=set()
    for line in o.splitlines():
        for x in syms:
            if x in line and (' g ' in line or ' .text' in line or ' w ' in line): s.add(x)
    return s
need=[]
for f in extras:
    d=defs(os.path.join(OUT,f))
    if d: print('DEF',f,sorted(d)); need.append(f)
print('NEED_COUNT',len(need))
sel=[os.path.join(GZ,f) for f in gz]+[os.path.join(OUT,f) for f in need]
lib=os.path.join(OUT,'ninfer_hip.lib')
if os.path.exists(lib): os.remove(lib)
lst=os.path.join(OUT,'_mem_h12.txt'); open(lst,'w').write('\n'.join(sel)+'\n')
r=subprocess.run([AR,'rcs',lib,'@'+lst],cwd=OUT,capture_output=True,text=True)
print('members=%d rc=%d'%(len(sel),r.returncode))