import os, shutil, time
B = r"D:\ninfer-hip-migrate\build"
src = os.path.join(B, "ninfer_mini.exe")
cp = os.path.join(B, "_t_copy2.exe")
ctl = os.path.join(B, "_t_ctl.bin")
print("src exists", os.path.exists(src), os.path.getsize(src))
t0 = time.time()
shutil.copyfile(src, cp)
with open(ctl, "wb") as f:
    f.write(os.urandom(1 << 20) * 195)
print("created", os.path.getsize(cp), os.path.getsize(ctl))
for i in range(6):
    time.sleep(7)
    def st(p):
        try: return "OK(%d)" % os.stat(p).st_size
        except Exception as e: return "MISS"
    print("%5.1fs cp=%s ctl=%s" % (time.time() - t0, st(cp), st(ctl)))
