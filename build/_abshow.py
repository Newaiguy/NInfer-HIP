import io
for tag in ("A","B"):
    p = r"D:\ninfer-hip-migrate\build\_ab_%s.txt" % tag
    try:
        t = io.open(p, encoding="utf-8", errors="replace").read()
    except Exception as e:
        print(tag, "ERR", e); continue
    lines = [l for l in t.splitlines() if l.strip()]
    print("=== ARM", tag, "lines", len(lines))
    for l in lines[-14:]:
        print("   ", l[:160])
