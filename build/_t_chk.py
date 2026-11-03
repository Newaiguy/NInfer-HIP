import os
p = r"D:\ninfer-hip-migrate\build\infer_mini_nordc.exe"
print("exists", os.path.exists(p))
try:
    f = os.open(p, os.O_RDONLY); print("open ok", os.path.getsize(p)); os.close(f)
except Exception as e:
    print("open EXC", type(e).__name__, e)
