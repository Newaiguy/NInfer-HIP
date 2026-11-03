import io, os
srcs = ["probe_rebuilt/ARCH_MASTER.md","probe_rebuilt/ARCH_AMD_GFX12.md","probe_rebuilt/README_MIGRATION.md"]
buf = []
for p in srcs:
    if not os.path.exists(p): continue
    with open(p, "rb") as f:
        t = f.read().decode("utf-8", "replace")
    for line in t.splitlines():
        if line.lstrip().startswith("#"): continue
        buf.append(line)
text = "\n".join(buf)
# repeat to reach ~66K chars
out = []
while sum(len(x) for x in out) < 66000:
    out.append(text)
body = "\n".join(out)
with open("tasks_ascii64k.txt","w",encoding="utf-8",newline="\n") as f:
    f.write("###ID ascii64k\n")
    f.write(body)
    f.write("\n")
print(len(body))
