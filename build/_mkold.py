import os,subprocess,shutil
OUT=r'D:\ninfer-hip-migrate\build_nordc'
AR=r'C:\Program Files\AMD\ROCm\7.2\bin\llvm-ar.exe'
import sys
mode=sys.argv[1]
old=[m for m in subprocess.run([AR,'t',os.path.join(OUT,'ninfer_hip.lib.goldbak')],capture_output=True,text=True).stdout.split() if m]
targets=['attn_input_gemm_splitk','dflash2_attn_input','context_kv_materialize','dynamic_grouped_conv','gdn_input_gemm_splitk','linear_add_gemm_splitk','gated_delta_net_recurrent','pair_gemm','dflash2_linear_swiglu','linear_swiglu_gemm_splitk','linear_topk','causal_softmax_attention','prompt.cu.o','ggml_vec_','decode_t1_wmma_launch']
def pick(name):
    lm=os.path.join(OUT,'_lib_members',name)
    if False: return lm
    if mode=='h9' and 'ggml_vec' in name:
        alt=os.path.join(OUT,name.replace('.cu.o','').replace('.o','')+'.debugoff.o')
        if os.path.exists(alt): return alt
    return None
sel=[];rep=0
for m in old:
    p=os.path.join(OUT,m)
    if any(t in m for t in targets):
        q=pick(m)
        if q: sel.append(q); rep+=1; continue
    sel.append(p)
lib=os.path.join(OUT,'ninfer_hip.lib')
if os.path.exists(lib): os.remove(lib)
lst=os.path.join(OUT,'_mem_%s.txt'%mode)
open(lst,'w').write('\n'.join(sel)+'\n')
r=subprocess.run([AR,'rcs',lib,'@'+lst],cwd=OUT,capture_output=True,text=True)
print('mode=%s members=%d replaced=%d ar_rc=%d err=%s'%(mode,len(sel),rep,r.returncode,(r.stderr or '')[:150]))
print('lib bytes=%d'%os.path.getsize(lib))