import os, shutil, time
src = r"D:\ninfer-hip-migrate\build\infer_mini_nordc.exe"
dst = r"D:\ninfer-hip-migrate\build\zz2.exe"
t0 = time.time()
last = None
while time.time() - t0 < 300:
    if os.path.exists(src):
        try:
            sz = os.path.getsize(src)
            if sz > 1000000:
                shutil.copyfile(src, dst)
                print("COPIED", sz, "after", round(time.time() - t0, 1), "s")
                break
        except Exception as e:
            last = e
    time.sleep(1.0)
else:
    print("FAILED-BOTH", last)
