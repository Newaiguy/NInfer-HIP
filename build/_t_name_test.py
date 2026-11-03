import os, shutil, time
B = r"D:\ninfer-hip-migrate\build"
src = os.path.join(B, "ninfer_mini.exe")
a = os.path.join(B, "infer_mini_nordc.exe")
b = os.path.join(B, "infer_v2.exe")
t0 = time.time()
for d in (a, b):
    try:
        shutil.copyfile(src, d); print("made", os.path.basename(d), os.path.getsize(d), flush=True)
    except Exception as e:
        print("FAIL", d, type(e).__name__, e, flush=True)
for i in range(9):
    def s(p):
        try: return "OK(%d)" % os.stat(p).st_size
        except Exception: return "MISS"
    print("%5.1fs nordc=%s v2=%s" % (time.time()-t0, s(a), s(b)), flush=True)
    time.sleep(8)
