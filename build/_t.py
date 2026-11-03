
import os
p1 = r"D:\ninfer-hip-migrate\releases\infer-hip-0.1.0-pre-r6\src\infer"
p2 = "\\\\?\\" + p1
for p in (p1, p2):
    try:
        print(repr(p), "exists=", os.path.exists(p))
        print("  listdir:", os.listdir(p)[:5])
    except Exception as e:
        print(repr(p), "ERR", type(e).__name__, e)
