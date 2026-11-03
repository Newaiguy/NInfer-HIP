import os
srcs = ["probe_rebuilt/ARCH_MASTER.md","probe_rebuilt/ARCH_AMD_GFX12.md","probe_rebuilt/README_MIGRATION.md","probe_rebuilt/HANDOFF_B34_MTP_CACHED_WMMA.md"]
buf = []
for p in srcs:
    if not os.path.exists(p): continue
    with open(p, "rb") as f:
        t = f.read().decode("utf-8", "replace")
    for line in t.splitlines():
        if line.lstrip().startswith("#"): continue
        buf.append(line)
text = "\n".join(buf)
target = 252000
out = []; n = 0; i = 0
while n < target:
    seg = text + "\n(part %d)\n" % i
    out.append(seg); n += len(seg); i += 1
body = "\n".join(out)
with open("tasks_ascii127k.txt","w",encoding="utf-8",newline="\n") as f:
    f.write("###ID ascii127k\n"); f.write(body); f.write("\n")
print(len(body))
