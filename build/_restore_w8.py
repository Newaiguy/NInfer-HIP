
import os, subprocess, sys, glob, time
ROOT=r"D:\ninfer-hip-migrate"; BIN=os.path.join(ROOT,"build"); PY=sys.executable
env=dict(os.environ); env["PATH"]="C:\\Program Files\\AMD\\ROCm\\7.2\\bin;"+env["PATH"]
e2=dict(env); e2["NINFER_EXTRA_DEFS"]="-DNINFER_VEC_DEBUG_OFF"
tus=sorted(os.path.relpath(p, os.path.join(ROOT,"ninfer","src")) for p in glob.glob(os.path.join(ROOT,"ninfer","src","ops","linear","gguf","ggml_vec_*.cu")))
for tu in tus:
    r=subprocess.run([PY, os.path.join(ROOT,"probe_rebuilt","compile_one.py"), tu],capture_output=True,text=True,env=e2)
    if r.returncode: print("FAIL",tu,r.stderr[-200:],flush=True); sys.exit(1)
    r=subprocess.run([PY, os.path.join(ROOT,"probe_rebuilt","swap_lib.py"), tu],capture_output=True,text=True,env=env)
    if r.returncode: print("SWAPFAIL",tu,r.stdout[-200:],flush=True); sys.exit(1)
print("rebuilt", len(tus), flush=True)
r=subprocess.run([PY, os.path.join(ROOT,"probe_rebuilt","link_exe.py")],capture_output=True,text=True,env=dict(env,NINFER_NORDC="1"))
print("link rc",r.returncode,(r.stdout or "")[-60:],flush=True)
print("exe", os.path.getsize(os.path.join(BIN,"infer_mini_nordc.exe")),flush=True)
