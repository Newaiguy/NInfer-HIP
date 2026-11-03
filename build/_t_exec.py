import os, subprocess
for name in ["infer_run.exe","infer_mini_nordc_ktile.exe","ninfer_mini.exe","bench_gemv_bw.exe"]:
    p = os.path.join(r"D:\ninfer-hip-migrate\build", name)
    try:
        r = subprocess.run([p], capture_output=True, timeout=15)
        print(name, "rc", hex(r.returncode & 0xffffffff), r.stdout[:60])
    except Exception as e:
        print(name, "EXC", type(e).__name__, e)
