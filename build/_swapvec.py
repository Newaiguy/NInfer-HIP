import os,subprocess,shutil
ROOT=r"D:\ninfer-hip-migrate"; OUT=os.path.join(ROOT,"build_nordc")
AR=r"C:\Program Files\AMD\ROCm\7.2\bin\llvm-ar.exe"
g5=os.path.join(OUT,"ninfer_hip.lib.g5"); gb=os.path.join(OUT,"ninfer_hip.lib.goldbak")
lib=os.path.join(OUT,"ninfer_hip.lib")
tmp=os.path.join(ROOT,"build","_g5vec"); os.makedirs(tmp,exist_ok=True)
names=[m for m in subprocess.run([AR,"t",g5],capture_output=True,text=True).stdout.split() if "ggml_vec_" in m]
print("vec members:",len(names))
shutil.copy(gb,lib)
for n in names:
    data=subprocess.run([AR,"p",g5,n],capture_output=True).stdout
    p=os.path.join(tmp,n); open(p,"wb").write(data)
    subprocess.run([AR,"r",lib,p],capture_output=True)
print("replaced into goldbak-based lib")
