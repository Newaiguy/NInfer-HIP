import io
p=r"D:\ninfer-hip-migrate\build\_smoke.txt"
t=io.open(p,encoding="utf-8",errors="replace").read()
for ln in t.splitlines():
    if ln.startswith("===END") or ln.startswith("===IDS") or ln.startswith("===TASK"):
        print(ln[:200])
i=t.find("===TASK")
print("---BODY---")
print(t[i:i+400].replace("\n"," | ")[:400])
