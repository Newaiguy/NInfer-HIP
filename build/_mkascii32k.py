import os, re
cands = [
    r"D:\ninfer-hip-migrate\probe_rebuilt\_tern_dis.txt",
    r"D:\ninfer-hip-migrate\milestones\20260928_decode26_prefill431\probe\raw_layout9.txt",
    r"D:\ninfer-hip-migrate\probe_rebuilt\ARCH_MASTER.md",
    r"D:\ninfer-hip-migrate\probe_rebuilt\ARCH_AMD_GFX12.md",
    r"D:\ninfer-hip-migrate\probe_rebuilt\README_MIGRATION.md",
]
def ascii_ratio(s):
    if not s: return 0.0
    a = sum(1 for ch in s if 32 <= ord(ch) < 127 or ch in "\n\t")
    return a / len(s)
out = []
total = 0
for p in cands:
    if not os.path.exists(p): continue
    txt = open(p, encoding="utf-8", errors="replace").read()
    keep = []
    for line in txt.splitlines():
        if line.startswith("#"): continue
        if ascii_ratio(line) < 0.98: continue
        keep.append(line)
    body = "\n".join(keep)
    body = re.sub(r"\n{3,}", "\n\n", body)
    print(p, "raw", len(txt), "ascii-body", len(body))
    if len(body) < 2000: continue
    need = 82000 - total
    if need <= 0: break
    out.append(body[:need])
    total += len(out[-1])
print("total chars", total)
doc = "###ID ascii32k\n\n" + "\n\n".join(out)
open(r"D:\ninfer-hip-migrate\tasks_ascii32k.txt", "w", encoding="utf-8", newline="\n").write(doc)
print("written", len(doc))
