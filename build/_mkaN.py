import sys, os
srcs = ["probe_rebuilt/ARCH_MASTER.md","probe_rebuilt/ARCH_AMD_GFX12.md","probe_rebuilt/README_MIGRATION.md","probe_rebuilt/HANDOFF_B34_MTP_CACHED_WMMA.md"]
buf = []
for p in srcs:
    if not os.path.exists(p): continue
    t = open(p, "rb").read().decode("utf-8", "replace")
    for line in t.splitlines():
        if line.lstrip().startswith("#"): continue
        buf.append(line)
text = "\n".join(buf)
target = int(sys.argv[1]); name = sys.argv[2]
out = []; n = 0; i = 0
while n < target:
    seg = text + "\n(part %d)\n" % i
    need = target - n
    if len(seg) > need: seg = seg[:need]
    out.append(seg); n += len(seg); i += 1
body = "".join(out)
with open(name, "w", encoding="utf-8", newline="\n") as f:
    f.write("###ID %s\n" % name.replace(".txt","")); f.write(body); f.write("\n")
print(len(body), name)
