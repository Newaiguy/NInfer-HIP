import os
d = r"D:\ninfer-hip-migrate\build"
hits = [n for n in os.listdir(d) if "nordc" in n.lower() or n.lower().startswith("ninfer")]
for n in sorted(hits):
    p = os.path.join(d, n)
    try: print("OK  ", n, os.path.getsize(p))
    except Exception as e: print("MISS", n, type(e).__name__)
