import os, subprocess, sys, time
SRC=r"D:\ninfer-hip-migrate\ninfer\src"; INC=r"D:\ninfer-hip-migrate\ninfer\include"
SHIM=r"D:\ninfer-hip-migrate\shim"; OUT=r"D:\ninfer-hip-migrate\build_nordc"
JINJA=r"D:\ninfer-hip-migrate\ninfer\third_party\llama-jinja"
sys.path.insert(0, r"D:\ninfer-hip-migrate\probe_rebuilt")
import link_exe as le
flags = ["--offload-arch=gfx1201","-mno-wavefrontsize64","-std=c++20","-O2",
         "-I"+SHIM,"-I"+SRC,"-I"+INC,"-D__HIP_PLATFORM_AMD__","-D__CUDACC__",
         r"C:\Program Files\AMD\ROCm\7.2\lib\hipblas.lib",
         r"C:\Program Files\AMD\ROCm\7.2\lib\rocblas.lib",
         os.path.join(OUT,"ninfer_hip.lib"), os.path.join(OUT,"mini_main.obj"),
         "-o", r"D:\ninfer-hip-migrate\build\_t_lk1.exe"]
t0=time.time()
r = subprocess.run([r"C:\Program Files\AMD\ROCm\7.2\bin\hipcc.exe"]+flags, capture_output=True, text=True, errors="replace", env=le.ENV, cwd=OUT, timeout=1800)
print("rc",r.returncode,"%.1fs"%(time.time()-t0))
print("STDOUT tail:", (r.stdout or "")[-1500:])
print("STDERR tail:", (r.stderr or "")[-3000:])
p = r"D:\ninfer-hip-migrate\build\_t_lk1.exe"
try: print("out", os.path.getsize(p))
except Exception as e: print("out MISS", e)
