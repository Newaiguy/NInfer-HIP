import os, shutil, time
src = r"D:\ninfer-hip-migrate\build\infer_mini_nordc.exe"
dst = r"D:\ninfer-hip-migrate\build\zz_link_copy.exe"
t0 = time.time()
while time.time() - t0 < 900:
    if os.path.exists(src):
        try:
            sz = os.path.getsize(src)
            if sz > 1000000:
                shutil.copyfile(src, dst)
                if os.path.getsize(dst) == sz:
                    print("COPIED", sz, "after", round(time.time()-t0,2), "s")
                    break
        except Exception as e:
            print("retry:", e)
    time.sleep(0.02)
else:
    print("NEVER-APPEARED")
