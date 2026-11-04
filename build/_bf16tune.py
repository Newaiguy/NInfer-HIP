import subprocess, os, statistics
root=r"D:\ninfer-hip-migrate"; cwd=os.path.join(root,"build")
model=r"E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer"
rel="ops/linear_add/bf16/bf16_linear_add_decode.cu"
src=os.path.join(root,"ninfer","src",rel.replace("/",os.sep))
orig=open(src,encoding="utf-8").read()
base=dict(os.environ); base["PATH"]=r"C:\Program Files\AMD\ROCm\7.2\bin;"+base["PATH"]
def build():
    env=dict(base); env["NINFER_EXTRA_DEFS"]="-DNINFER_VEC_DEBUG_OFF"
    a=subprocess.run(["python",r"probe_rebuilt\compile_one.py",rel],capture_output=True,text=True,env=env,cwd=root)
    if a.returncode: print("BUILD FAIL", a.stdout[-500:], a.stderr[-800:],flush=True); return False
    subprocess.run(["python",r"probe_rebuilt\swap_lib.py",rel],capture_output=True,text=True,env=env,cwd=root)
    e2=dict(env); e2["NINFER_NORDC"]="1"
    subprocess.run(["python",r"probe_rebuilt\link_exe.py"],capture_output=True,text=True,env=e2,cwd=root)
    return True
def run(tag):
    env=dict(base); env["NINFER_STEP_T"]="1"
    cmd=[os.path.join(cwd,"infer_mini_nordc.exe"),model,"--tasks",r"..\tasks_long.txt","--ctx","16384","--max-new","60","--kv","rk4v4-e8"]
    p=subprocess.run(cmd,capture_output=True,text=True,encoding="utf-8",errors="replace",env=env,cwd=cwd,timeout=900)
    ms=[float(l.split("ms=")[1]) for l in p.stderr.splitlines() if l.startswith("[step-t]")]
    print(tag,"n",len(ms),"med",round(statistics.median(ms),3) if ms else None,flush=True)
run("base")
for tag,olds,news in [("unroll4","Bf16PhaseOrder::RowSwizzled, 1, 2, 1, 1>","Bf16PhaseOrder::RowSwizzled, 1, 2, 4, 1>"),
                      ("vpl16","Bf16GemvSchedule<8, 2, 2, 8, 4,","Bf16GemvSchedule<8, 2, 2, 16, 8,")]:
    c=orig.replace(olds,news)
    if c==orig: print(tag,"PATCH-MISS",flush=True); continue
    open(src,"w",encoding="utf-8").write(c)
    if build(): run(tag)
open(src,"w",encoding="utf-8").write(orig)
build(); print("RESTORED",flush=True)
