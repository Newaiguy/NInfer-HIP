
import subprocess, os, statistics, sys
root=r"D:\ninfer-hip-migrate"; cwd=os.path.join(root,"build")
env=dict(os.environ); env["PATH"]=r"C:\Program Files\AMD\ROCm\7.2\bin;"+env["PATH"]
tu=r"ops\linear\gguf\ggml_vec_iq3_s.cu"
defs=sys.argv[1] if len(sys.argv)>1 else ""
def run(cmd,e=None):
    p=subprocess.run(cmd,capture_output=True,text=True,cwd=root,env=e or env,errors="replace")
    if p.returncode!=0: print("FAIL",cmd,"\n",p.stdout[-900:],p.stderr[-900:]); raise SystemExit(1)
    return p
d=("-DNINFER_VEC_DEBUG_OFF "+defs).strip()
run(["python",r"probe_rebuilt\compile_one.py",tu],dict(env,**{"NINFER_EXTRA_DEFS":d}))
run(["python",r"probe_rebuilt\swap_lib.py",tu])
run(["python",r"probe_rebuilt\link_exe.py"],dict(env,**{"NINFER_NORDC":"1"}))
exe=os.path.join(cwd,"infer_mini_nordc.exe")
model=r"E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer"
def stept(tasks,ctx,mn,extra=[]):
    cmd=[exe,model,"--tasks",tasks,"--ctx",str(ctx),"--max-new",str(mn),"--kv","rk4v4-e8"]+extra
    e=dict(env); e["NINFER_STEP_T"]="1"
    p=subprocess.run(cmd,capture_output=True,text=True,env=e,cwd=cwd,errors="replace")
    ms=[float(l.split("ms=")[1]) for l in p.stderr.splitlines() if l.startswith("[step-t]")]
    end=[l for l in p.stdout.splitlines() if l.startswith("===END")]
    return (statistics.median(ms) if ms else None, len(ms), end[-1] if end else "")
for name,tasks,ctx,mn,extra in [("1K",r"..\tasks_long.txt",16384,60,[]),("8K",r"..\tasks_cp8km.txt",16384,12,[])]:
    med,n,end=stept(tasks,ctx,mn,extra)
    print(name,"median",med,"n",n,"|",end)
