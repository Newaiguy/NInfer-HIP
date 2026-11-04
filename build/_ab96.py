
import subprocess, sys, os, json
ROOT=r"D:\ninfer-hip-migrate"; PY=sys.executable
env=dict(os.environ); env["PATH"]="C:\\Program Files\\AMD\\ROCm\\7.2\\bin;"+env["PATH"]
def gate(exe,arms):
    r=subprocess.run([PY,os.path.join(ROOT,"build","_gate.py"),"--exe",exe,"--arms",arms],capture_output=True,text=True,env=env,cwd=ROOT)
    return (r.stdout or "").strip().splitlines()
print("OLD6 8k:", gate(os.path.join(ROOT,"build","old6.exe"),"8k"), flush=True)
print("CUR  8k:", gate(os.path.join(ROOT,"build","infer_mini_nordc.exe"),"8k"), flush=True)
print("OLD6 96k:", gate(os.path.join(ROOT,"build","old6.exe"),"96k"), flush=True)
print("CUR  96k:", gate(os.path.join(ROOT,"build","infer_mini_nordc.exe"),"96k"), flush=True)
print("OLD6 96k b:", gate(os.path.join(ROOT,"build","old6.exe"),"96k"), flush=True)
print("CUR  96k b:", gate(os.path.join(ROOT,"build","infer_mini_nordc.exe"),"96k"), flush=True)
