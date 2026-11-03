import io
for p in (r"D:\ninfer-hip-migrate\build\_dfids_log.txt", r"D:\ninfer-hip-migrate\build\_dfids.txt"):
    try: t=io.open(p,encoding="utf-8",errors="replace").read()
    except Exception as e: print(p,"ERR",e); continue
    print("=== FILE",p.split("\\")[-1], len(t))
    keep=[l for l in t.splitlines() if ("dflash" in l) or ("rc=" in l) or ("linked" in l) or ("error" in l.lower()) or l.startswith("===END")]
    print("\n".join(keep[:40])[:2000])
