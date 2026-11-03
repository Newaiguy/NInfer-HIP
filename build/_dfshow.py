import io
for tag in ("A","B","C"):
    p=r"D:\ninfer-hip-migrate\build\_df_%s.txt"%tag
    try: t=io.open(p,encoding="utf-8",errors="replace").read()
    except Exception as e: print(tag,"ERR",e); continue
    print("=== ARM",tag)
    for l in t.splitlines():
        s=l.strip()
        if s.startswith("===IDS") or s.startswith("===END") or s.startswith("[dflash-per-round]") or "error" in s.lower():
            print("  ",s[:170])
