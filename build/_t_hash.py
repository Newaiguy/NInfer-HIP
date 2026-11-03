import hashlib, os
for p in [r"D:\ninfer-hip-migrate\build\ninfer_mini_nordc.exe", r"D:\ninfer-hip-migrate\build\_t_lk1.exe"]:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    print(os.path.basename(p), os.path.getsize(p), h.hexdigest()[:16])
