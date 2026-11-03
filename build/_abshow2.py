import io, re
for tag in ("A","B"):
    p = r"D:\ninfer-hip-migrate\build\_ab_%s.txt" % tag
    t = io.open(p, encoding="utf-8", errors="replace").read()
    print("=== ARM", tag, "len", len(t))
    for l in t.splitlines():
        s = l.strip()
        if s.startswith("===IDS") or s.startswith("===END") or "prefill" in s or "decode" in s or "error" in s.lower() or s.startswith("--- "):
            print("   ", s[:200])
