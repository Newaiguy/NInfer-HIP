import io
t=io.open(r"D:\ninfer-hip-migrate\build\_dfids.txt",encoding="utf-8",errors="replace").read()
print("LEN",len(t))
for l in t.splitlines():
    if "ltk" in l or "proposal" in l or "draft2" in l.lower() or "warn" in l.lower() or "Error" in l:
        print(l[:200])
